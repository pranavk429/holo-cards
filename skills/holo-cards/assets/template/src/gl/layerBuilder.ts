/**
 * GPU-accelerated premultiplied RGBA visibility pyramid builder (WebGL 2 MRT).
 *
 * Replaces 4 full-res 2D canvases + getImageData + main-thread JS dilation loops with
 * two tiny WebGL 2 FBO passes (~0.3 ms on GPU, zero main-thread stalls, zero JS heap churn):
 *
 *   Pass 1 (Horizontal max-dilation): packs max(R, G) and G into an RG8 temp texture.
 *   Pass 2 (Vertical max-dilation + MRT punch-out): writes premultiplied RGBA directly into
 *          `distant` (hero + fg punched out) and `middle` (fg punched out), then calls
 *          gl.generateMipmap() so `revealed()` fills disoccluded holes with zero edge halo.
 */

export interface GpuVisibilityPyramids {
  distant: WebGLTexture;
  middle: WebGLTexture;
}

const FULLSCREEN_VS = /* glsl */ `#version 300 es
precision highp float;
out vec2 vUv;
void main() {
  vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  vUv = p;
  gl_Position = vec4(2.0 * p - 1.0, 0.0, 1.0);
}
`;

const DILATE_H_FS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;

in vec2 vUv;
out vec4 outMask;

uniform sampler2D uData;
uniform vec2 uTexel;
uniform int uRadiusHero;
uniform int uRadiusFg;

void main() {
  int maxR = max(uRadiusHero, uRadiusFg);
  float mHero = 0.0;
  float mFg = 0.0;
  for (int k = -16; k <= 16; ++k) {
    if (k < -maxR || k > maxR) continue;
    vec2 uv = clamp(vUv + vec2(float(k) * uTexel.x, 0.0), vec2(0.0), vec2(1.0));
    vec2 rg = texture(uData, uv).rg;
    if (abs(k) <= uRadiusHero) {
      mHero = max(mHero, max(rg.r, rg.g));
    }
    if (abs(k) <= uRadiusFg) {
      mFg = max(mFg, rg.g);
    }
  }
  outMask = vec4(mHero, mFg, 0.0, 1.0);
}
`;

const PUNCHOUT_V_FS = /* glsl */ `#version 300 es
precision highp float;
precision highp int;

in vec2 vUv;
layout(location = 0) out vec4 outDistant;
layout(location = 1) out vec4 outMiddle;

uniform sampler2D uArt;
uniform sampler2D uDilatedH;
uniform vec2 uTexel;
uniform int uRadiusHero;
uniform int uRadiusFg;

void main() {
  int maxR = max(uRadiusHero, uRadiusFg);
  float mHero = 0.0;
  float mFg = 0.0;
  for (int k = -16; k <= 16; ++k) {
    if (k < -maxR || k > maxR) continue;
    vec2 uv = clamp(vUv + vec2(0.0, float(k) * uTexel.y), vec2(0.0), vec2(1.0));
    vec2 rg = texture(uDilatedH, uv).rg;
    if (abs(k) <= uRadiusHero) {
      mHero = max(mHero, rg.r);
    }
    if (abs(k) <= uRadiusFg) {
      mFg = max(mFg, rg.g);
    }
  }

  vec3 art = texture(uArt, vUv).rgb;
  float alphaDist = 1.0 - smoothstep(0.08, 0.42, mHero);
  float alphaMid = 1.0 - smoothstep(0.08, 0.42, mFg);

  // Premultiplied alpha ready for hardware generateMipmap()
  outDistant = vec4(art * alphaDist, alphaDist);
  outMiddle = vec4(art * alphaMid, alphaMid);
}
`;

function compile(gl: WebGL2RenderingContext, type: number, src: string): WebGLShader {
  const sh = gl.createShader(type);
  if (!sh) throw new Error('Failed to create pyramid shader.');
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(sh) ?? 'unknown error';
    gl.deleteShader(sh);
    throw new Error(`Pyramid shader compile error:\n${log}`);
  }
  return sh;
}

function link(gl: WebGL2RenderingContext, vsSrc: string, fsSrc: string): WebGLProgram {
  const vs = compile(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compile(gl, gl.FRAGMENT_SHADER, fsSrc);
  const prog = gl.createProgram();
  if (!prog) throw new Error('Failed to create pyramid program.');
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(prog) ?? 'unknown error';
    gl.deleteProgram(prog);
    throw new Error(`Pyramid program link error:\n${log}`);
  }
  return prog;
}

function createEmptyTexture(
  gl: WebGL2RenderingContext,
  width: number,
  height: number,
  internalFormat: number,
  format: number,
  withMipmaps: boolean,
): WebGLTexture {
  const tex = gl.createTexture();
  if (!tex) throw new Error('Failed to allocate pyramid texture.');
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, internalFormat, width, height, 0, format, gl.UNSIGNED_BYTE, null);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(
    gl.TEXTURE_2D,
    gl.TEXTURE_MIN_FILTER,
    withMipmaps ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR,
  );
  gl.bindTexture(gl.TEXTURE_2D, null);
  return tex;
}

export class GpuPyramidBuilder {
  private readonly gl: WebGL2RenderingContext;
  private readonly progH: WebGLProgram;
  private readonly progV: WebGLProgram;
  private readonly fbo: WebGLFramebuffer;
  private readonly vao: WebGLVertexArrayObject | null;

  private readonly uHData: WebGLUniformLocation | null;
  private readonly uHTexel: WebGLUniformLocation | null;
  private readonly uHRadiusHero: WebGLUniformLocation | null;
  private readonly uHRadiusFg: WebGLUniformLocation | null;

  private readonly uVArt: WebGLUniformLocation | null;
  private readonly uVDilatedH: WebGLUniformLocation | null;
  private readonly uVTexel: WebGLUniformLocation | null;
  private readonly uVRadiusHero: WebGLUniformLocation | null;
  private readonly uVRadiusFg: WebGLUniformLocation | null;

  constructor(gl: WebGL2RenderingContext) {
    this.gl = gl;
    this.progH = link(gl, FULLSCREEN_VS, DILATE_H_FS);
    this.progV = link(gl, FULLSCREEN_VS, PUNCHOUT_V_FS);
    const fbo = gl.createFramebuffer();
    if (!fbo) throw new Error('Failed to create pyramid FBO.');
    this.fbo = fbo;
    this.vao = gl.createVertexArray();

    this.uHData = gl.getUniformLocation(this.progH, 'uData');
    this.uHTexel = gl.getUniformLocation(this.progH, 'uTexel');
    this.uHRadiusHero = gl.getUniformLocation(this.progH, 'uRadiusHero');
    this.uHRadiusFg = gl.getUniformLocation(this.progH, 'uRadiusFg');

    this.uVArt = gl.getUniformLocation(this.progV, 'uArt');
    this.uVDilatedH = gl.getUniformLocation(this.progV, 'uDilatedH');
    this.uVTexel = gl.getUniformLocation(this.progV, 'uTexel');
    this.uVRadiusHero = gl.getUniformLocation(this.progV, 'uRadiusHero');
    this.uVRadiusFg = gl.getUniformLocation(this.progV, 'uRadiusFg');
  }

  public build(
    artTex: WebGLTexture,
    dataTex: WebGLTexture,
    width: number,
    height: number,
  ): GpuVisibilityPyramids {
    const gl = this.gl;
    const radiusHero = Math.min(16, Math.max(2, Math.round(width / 260)));
    const radiusFg = Math.min(16, Math.max(2, Math.round(width / 280)));

    const tempH = createEmptyTexture(gl, width, height, gl.RGBA8, gl.RGBA, false);
    const distant = createEmptyTexture(gl, width, height, gl.RGBA8, gl.RGBA, true);
    const middle = createEmptyTexture(gl, width, height, gl.RGBA8, gl.RGBA, true);

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
    gl.bindVertexArray(this.vao);
    gl.viewport(0, 0, width, height);

    // Pass 1: horizontal dilation
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tempH, 0);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, null, 0);
    gl.drawBuffers([gl.COLOR_ATTACHMENT0]);

    gl.useProgram(this.progH);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, dataTex);
    gl.uniform1i(this.uHData, 0);
    gl.uniform2f(this.uHTexel, 1 / width, 1 / height);
    gl.uniform1i(this.uHRadiusHero, radiusHero);
    gl.uniform1i(this.uHRadiusFg, radiusFg);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    // Pass 2: vertical dilation + premultiplied punch-out via MRT
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, distant, 0);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, middle, 0);
    gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);

    gl.useProgram(this.progV);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, artTex);
    gl.uniform1i(this.uVArt, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, tempH);
    gl.uniform1i(this.uVDilatedH, 1);
    gl.uniform2f(this.uVTexel, 1 / width, 1 / height);
    gl.uniform1i(this.uVRadiusHero, radiusHero);
    gl.uniform1i(this.uVRadiusFg, radiusFg);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    // Unbind FBO before generating mipmaps
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, null, 0);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, null, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    gl.deleteTexture(tempH);

    gl.bindTexture(gl.TEXTURE_2D, distant);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.bindTexture(gl.TEXTURE_2D, middle);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.bindTexture(gl.TEXTURE_2D, null);

    return { distant, middle };
  }

  public dispose(): void {
    this.gl.deleteFramebuffer(this.fbo);
    if (this.vao) this.gl.deleteVertexArray(this.vao);
    this.gl.deleteProgram(this.progH);
    this.gl.deleteProgram(this.progV);
  }
}
