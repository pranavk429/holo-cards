(function(){const a=document.createElement("link").relList;if(a&&a.supports&&a.supports("modulepreload"))return;for(const o of document.querySelectorAll('link[rel="modulepreload"]'))r(o);new MutationObserver(o=>{for(const e of o)if(e.type==="childList")for(const n of e.addedNodes)n.tagName==="LINK"&&n.rel==="modulepreload"&&r(n)}).observe(document,{childList:!0,subtree:!0});function i(o){const e={};return o.integrity&&(e.integrity=o.integrity),o.referrerPolicy&&(e.referrerPolicy=o.referrerPolicy),o.crossOrigin==="use-credentials"?e.credentials="include":o.crossOrigin==="anonymous"?e.credentials="omit":e.credentials="same-origin",e}function r(o){if(o.ep)return;o.ep=!0;const e=i(o);fetch(o.href,e)}})();const fe={card:0,packed:1,"channel-r":2,"channel-g":3,"channel-b":4,"hole-fill":5},pe={frameless:0,holo:1,slab:2},ve=`#version 300 es
precision highp float;
out vec2 vUv;
void main() {
  vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  vUv = p;
  gl_Position = vec4(2.0 * p - 1.0, 0.0, 1.0);
}
`,Le=`#version 300 es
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
`,De=`#version 300 es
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
`;function ge(t,a,i){const r=t.createShader(a);if(!r)throw new Error("Failed to create pyramid shader.");if(t.shaderSource(r,i),t.compileShader(r),!t.getShaderParameter(r,t.COMPILE_STATUS)){const o=t.getShaderInfoLog(r)??"unknown error";throw t.deleteShader(r),new Error(`Pyramid shader compile error:
${o}`)}return r}function xe(t,a,i){const r=ge(t,t.VERTEX_SHADER,a),o=ge(t,t.FRAGMENT_SHADER,i),e=t.createProgram();if(!e)throw new Error("Failed to create pyramid program.");if(t.attachShader(e,r),t.attachShader(e,o),t.linkProgram(e),t.deleteShader(r),t.deleteShader(o),!t.getProgramParameter(e,t.LINK_STATUS)){const n=t.getProgramInfoLog(e)??"unknown error";throw t.deleteProgram(e),new Error(`Pyramid program link error:
${n}`)}return e}function te(t,a,i,r,o,e){const n=t.createTexture();if(!n)throw new Error("Failed to allocate pyramid texture.");return t.bindTexture(t.TEXTURE_2D,n),t.texImage2D(t.TEXTURE_2D,0,r,a,i,0,o,t.UNSIGNED_BYTE,null),t.texParameteri(t.TEXTURE_2D,t.TEXTURE_WRAP_S,t.CLAMP_TO_EDGE),t.texParameteri(t.TEXTURE_2D,t.TEXTURE_WRAP_T,t.CLAMP_TO_EDGE),t.texParameteri(t.TEXTURE_2D,t.TEXTURE_MAG_FILTER,t.LINEAR),t.texParameteri(t.TEXTURE_2D,t.TEXTURE_MIN_FILTER,e?t.LINEAR_MIPMAP_LINEAR:t.LINEAR),t.bindTexture(t.TEXTURE_2D,null),n}class Se{gl;progH;progV;fbo;vao;uHData;uHTexel;uHRadiusHero;uHRadiusFg;uVArt;uVDilatedH;uVTexel;uVRadiusHero;uVRadiusFg;constructor(a){this.gl=a,this.progH=xe(a,ve,Le),this.progV=xe(a,ve,De);const i=a.createFramebuffer();if(!i)throw new Error("Failed to create pyramid FBO.");this.fbo=i,this.vao=a.createVertexArray(),this.uHData=a.getUniformLocation(this.progH,"uData"),this.uHTexel=a.getUniformLocation(this.progH,"uTexel"),this.uHRadiusHero=a.getUniformLocation(this.progH,"uRadiusHero"),this.uHRadiusFg=a.getUniformLocation(this.progH,"uRadiusFg"),this.uVArt=a.getUniformLocation(this.progV,"uArt"),this.uVDilatedH=a.getUniformLocation(this.progV,"uDilatedH"),this.uVTexel=a.getUniformLocation(this.progV,"uTexel"),this.uVRadiusHero=a.getUniformLocation(this.progV,"uRadiusHero"),this.uVRadiusFg=a.getUniformLocation(this.progV,"uRadiusFg")}build(a,i,r,o){const e=this.gl,n=Math.min(16,Math.max(2,Math.round(r/260))),u=Math.min(16,Math.max(2,Math.round(r/280))),f=te(e,r,o,e.RGBA8,e.RGBA,!1),p=te(e,r,o,e.RGBA8,e.RGBA,!0),h=te(e,r,o,e.RGBA8,e.RGBA,!0);return e.bindFramebuffer(e.FRAMEBUFFER,this.fbo),e.bindVertexArray(this.vao),e.viewport(0,0,r,o),e.framebufferTexture2D(e.FRAMEBUFFER,e.COLOR_ATTACHMENT0,e.TEXTURE_2D,f,0),e.framebufferTexture2D(e.FRAMEBUFFER,e.COLOR_ATTACHMENT1,e.TEXTURE_2D,null,0),e.drawBuffers([e.COLOR_ATTACHMENT0]),e.useProgram(this.progH),e.activeTexture(e.TEXTURE0),e.bindTexture(e.TEXTURE_2D,i),e.uniform1i(this.uHData,0),e.uniform2f(this.uHTexel,1/r,1/o),e.uniform1i(this.uHRadiusHero,n),e.uniform1i(this.uHRadiusFg,u),e.drawArrays(e.TRIANGLES,0,3),e.framebufferTexture2D(e.FRAMEBUFFER,e.COLOR_ATTACHMENT0,e.TEXTURE_2D,p,0),e.framebufferTexture2D(e.FRAMEBUFFER,e.COLOR_ATTACHMENT1,e.TEXTURE_2D,h,0),e.drawBuffers([e.COLOR_ATTACHMENT0,e.COLOR_ATTACHMENT1]),e.useProgram(this.progV),e.activeTexture(e.TEXTURE0),e.bindTexture(e.TEXTURE_2D,a),e.uniform1i(this.uVArt,0),e.activeTexture(e.TEXTURE1),e.bindTexture(e.TEXTURE_2D,f),e.uniform1i(this.uVDilatedH,1),e.uniform2f(this.uVTexel,1/r,1/o),e.uniform1i(this.uVRadiusHero,n),e.uniform1i(this.uVRadiusFg,u),e.drawArrays(e.TRIANGLES,0,3),e.framebufferTexture2D(e.FRAMEBUFFER,e.COLOR_ATTACHMENT0,e.TEXTURE_2D,null,0),e.framebufferTexture2D(e.FRAMEBUFFER,e.COLOR_ATTACHMENT1,e.TEXTURE_2D,null,0),e.bindFramebuffer(e.FRAMEBUFFER,null),e.deleteTexture(f),e.bindTexture(e.TEXTURE_2D,p),e.generateMipmap(e.TEXTURE_2D),e.bindTexture(e.TEXTURE_2D,h),e.generateMipmap(e.TEXTURE_2D),e.bindTexture(e.TEXTURE_2D,null),{distant:p,middle:h}}dispose(){this.gl.deleteFramebuffer(this.fbo),this.vao&&this.gl.deleteVertexArray(this.vao),this.gl.deleteProgram(this.progH),this.gl.deleteProgram(this.progV)}}const ke=`#version 300 es
precision highp float;

out vec2 vFrameUv;

void main() {
  vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  // Top-left (0,0) -> bottom-right (1,1) in studio camera coordinates
  vFrameUv = vec2(p.x, 1.0 - p.y);
  gl_Position = vec4(2.0 * p - 1.0, 0.0, 1.0);
}
`,_e=`#version 300 es
precision highp float;
precision highp int;

in vec2 vFrameUv;
out vec4 outColor;

uniform sampler2D uArt;
uniform sampler2D uData;
uniform sampler2D uDistant; // premultiplied RGBA with hero + fg punched out
uniform sampler2D uMiddle;  // premultiplied RGBA with fg punched out

uniform vec2 uAngle;        // normalized tilt [-1..1]
uniform float uPhase;       // continuous clock in radians
uniform float uTime;        // elapsed seconds
uniform float uParallax;    // parallax depth multiplier (1.0 = natural physical scale)
uniform float uFoil;        // foil weight multiplier (1.0 = reference enamel weight)
uniform int uViewMode;      // 0=card, 1=packed, 2=R, 3=G, 4=B, 5=hole-fill
uniform int uFrameMode;     // 0=frameless, 1=holo (thin lip), 2=slab (slim frame)
uniform float uTheme;       // 0 = dark studio, 1 = seamless white studio
uniform float uExportMode;  // 1 = 4:5 social video export (full 3D card over lush art-matched backdrop)

uniform vec2 uStudioSize;   // canonical studio dimensions (height = 1350.0, width = 1350.0 * aspect)
uniform mat3 uAxes;         // 3D rotation matrix (yaw, pitch, roll + flip)
uniform vec2 uAxis;         // projected optical pivot in canonical studio units
uniform float uPaperWidth;  // card width in canonical studio units
uniform float uCardAspect;  // width / height of artwork (e.g. 0.5625 tall, 0.6667 portrait, 1.0 square)
uniform float uRise;        // lift height during flip [0..1]
uniform vec2 uFlares;       // corner optical star flare intensities

uniform vec2 uCloseupAnchor;
uniform vec2 uGlintA;
uniform vec2 uGlintB;
uniform vec2 uGlintC;
uniform vec3 uSparkColor;

const float TAU = 6.283185307;
const float FOCAL = 3100.0;
const float DZ = 0.0048; // physical extruded card slab half-thickness

float gauss(float t) {
  return exp(-t * t);
}

float spot(vec2 q) {
  return exp(-dot(q, q));
}

float glowSpot(vec2 v, float r) {
  return exp(-dot(v, v) / (r * r));
}

float noise2(vec2 p) {
  vec3 v = fract(p.xyx * vec3(0.1031, 0.1030, 0.0973));
  v += dot(v, v.yzx + 33.33);
  return fract((v.x + v.y) * v.z);
}

mat2 turn(float k) {
  float c = cos(k), s = sin(k);
  return mat2(c, s, -s, c);
}

// 4-point cross starburst used on brightest foil flecks and pinpoint glints
float burst(vec2 v) {
  vec2 a = abs(v);
  return 0.85 * exp(-a.x * 1.25 - a.y * 17.0)
       + 0.67 * exp(-a.x * 18.0 - a.y * 0.88)
       + 0.32 * spot(v);
}

// Optical corner lens flare
float cornerSparkle(vec2 v) {
  v = mat2(0.989, -0.147, 0.147, 0.989) * v;
  float ray = exp(-abs(v.x) * 0.055 - abs(v.y) * 0.8)
            + exp(-abs(v.y) * 0.040 - abs(v.x) * 1.14);
  return ray + glowSpot(v, 7.0) * 0.39 + glowSpot(v, 21.0) * 0.22;
}

vec2 cardDims() {
  return vec2(1.0, 1.0 / max(0.4, uCardAspect));
}

float sdCard(vec2 v, vec2 dims) {
  float r = 0.042;
  vec2 h = abs(v) - dims * 0.5 + r;
  return min(max(h.x, h.y), 0.0) + length(max(h, vec2(0.0))) - r;
}

vec2 clampUv(vec2 uv) {
  return clamp(uv, vec2(0.0015), vec2(0.9985));
}

// Premultiplied mip-pyramid inpainting: walks coarse->fine mips and unpremultiplies,
// filling disoccluded holes purely from nearest visible neighbors (zero foreground bleed).
vec3 revealed(sampler2D layer, vec2 uv) {
  uv = clampUv(uv);
  vec4 a = textureLod(layer, uv, 0.0);
  if (a.a > 0.994) return a.rgb / max(0.001, a.a);

  vec4 avg = textureLod(layer, uv, 8.5);
  for (int i = 7; i >= 1; --i) {
    vec4 zone = textureLod(layer, uv, float(i));
    avg = mix(avg, zone, smoothstep(0.014, 0.32, zone.a));
    if (zone.a < 0.003 && i < 4) break;
  }
  vec3 fill = avg.rgb / max(0.002, avg.a);
  return a.rgb + (1.0 - a.a) * fill;
}

// 4-frequency enamel holographic foil:
// broad satin band + razor-sharp knife-edge gloss + prism dispersion + starburst flecks
vec3 enamel(vec3 ink, vec2 p, float weight, float tint) {
  if (weight <= 0.001) return ink;
  vec2 dims = cardDims();
  vec2 a = p * dims;

  // Exact tilt-keyed light band equation from the thread
  float v = 0.79 * p.x + 0.52 * p.y - 0.695
          + 0.93 * uAngle.x - 0.42 * uAngle.y + 0.12 * sin(uPhase);

  vec3 opal = 0.54 + 0.46 * cos(vec3(0.0, 4.19, 2.09) + v * 9.7 + p.y * 2.3 + tint);
  float line = gauss(v * 4.1);
  float fine = gauss((v - 0.117) * 30.0);
  float light = 0.020 + 0.112 * line + 0.042 * fine;

  // Rotated micron-scale glitter fleck lattice with 4-point starbursts on brightest 15%
  vec2 grid = turn(0.48) * a * 37.0;
  vec2 tile = floor(grid);
  float seed = noise2(tile);
  vec2 loc = fract(grid) - 0.16 - 0.68 * vec2(noise2(tile + 19.0), noise2(tile - 8.0));
  float fleck = (1.0 - smoothstep(0.025, 0.078, length(loc))) * step(0.51, seed);
  float shine = gauss((v + 0.44 * (seed - 0.5)) * 8.0);
  float glint = (seed > 0.85 ? burst(loc * 3.7) : 0.0) * shine;

  float prism = gauss(6.5 * (v + 0.54));
  float f = 0.13 * prism + light + 0.60 * fleck * (0.16 + shine) + glint * 0.78;

  // Shadow-preserving blend: bright skin/whites stay clean while colors & shadows glow
  return ink + weight * (0.10 + 0.90 * opal) * f * (1.0 - ink * 0.77) + 0.044 * weight * line;
}

// Gentle drifting atmospheric motes / sunlit petals locked to card parallax (100% loop-exact over uPhase in [0, TAU))
vec3 floatingMotes(vec3 color, vec2 p, float scale, float seed, float intensity) {
  vec2 dims = cardDims();
  vec2 uv = p * dims - uAngle * 0.038 * scale;
  vec2 q = uv * 8.5 / scale;
  q.y -= (uPhase / TAU) * 6.0;
  q.x += 0.24 * sin(uPhase * 2.0 + uv.y * 4.5 + seed) + 0.14 * cos(uPhase * 3.0 + uv.x * 5.2);
  vec2 tile = floor(q);
  tile.y = mod(tile.y, 6.0);
  float id = noise2(tile + seed);
  vec2 v = fract(q) - 0.16 - 0.68 * vec2(noise2(tile - 31.0), noise2(tile + 64.7));
  float amp = (0.55 + 0.45 * cos(uPhase * 4.0 + id * 70.0)) * smoothstep(0.56, 0.90, id);
  vec2 s = turn(-0.32 + 1.11 * sin(id * 51.0 + uPhase * 2.0)) * v;
  float core = spot(s * vec2(44.0, 14.0));
  vec3 light = uSparkColor * (0.48 * spot(s * 7.5) + core) + vec3(1.0, 0.95, 0.84) * core * 0.85;
  return color + light * amp * intensity;
}

// Specular pinpoint glint anchored to a specific feature in artwork UV space
float pinGlint(vec2 uv, vec2 at, float pace) {
  vec2 dims = cardDims();
  vec2 delta = (uv - at) * dims * 62.0;
  return burst(delta) * pow(0.5 + 0.5 * cos(uPhase * pace + at.x * 19.0 + uAngle.x * 4.8), 6.0);
}

// Ultra-thin crisp brushed foil lip (keeps ~97% of the card pure artwork)
vec3 thinFoilLip(vec3 ink, vec2 p, vec2 dims) {
  if (uFrameMode == 0) {
    // Pure frameless rounded artwork
    return ink;
  }

  float d = -sdCard((p - 0.5) * dims, dims) * 1200.0;
  float shine = 0.5 + 0.5 * cos(10.0 * p.x + 5.0 * p.y + uAngle.x * 5.0 + uAngle.y * 2.0);
  vec3 hue = 0.5 + 0.5 * cos(vec3(1.22, 3.98, 6.1) + p.x * 8.0 + p.y * 6.0 + uAngle.x * 3.5 + 0.5 * sin(uPhase));
  vec3 alloy = mix(vec3(0.52, 0.58, 0.70), vec3(0.97, 1.0, 1.0), 0.28 + 0.72 * shine);
  alloy += 0.24 * (hue - 0.4) + 0.16 * gauss((d - 4.0) * 0.72);
  vec3 navy = vec3(0.055, 0.058, 0.115);

  if (uFrameMode == 1) {
    // Whisper-thin double-hairline metallic foil lip (~13 px out of 1200)
    vec3 band = mix(navy, alloy, smoothstep(0.8, 2.2, d) - smoothstep(7.2, 8.8, d));
    band = mix(band, alloy, smoothstep(10.2, 11.4, d) - smoothstep(12.6, 13.8, d));
    return mix(band, ink, smoothstep(14.0, 15.2, d));
  } else {
    // Slim collector slab border (~24 px with fine inner alloy pinline)
    vec3 slab = mix(vec3(0.11, 0.105, 0.145), vec3(0.955, 0.945, 0.935), uTheme);
    slab += 0.11 * (hue - 0.45) * uFoil;
    vec3 band = mix(navy, alloy, smoothstep(0.8, 2.4, d) - smoothstep(6.0, 7.6, d));
    band = mix(band, slab, smoothstep(7.6, 9.2, d));
    band = mix(band, alloy, smoothstep(20.0, 21.3, d) - smoothstep(22.8, 24.0, d));
    return mix(band, ink, smoothstep(24.2, 25.5, d));
  }
}

// Core multi-plane parallax scene (used for both front face and zoomed close-up reverse)
vec3 printScene(vec2 p, vec2 center, float span, float isCloseup) {
  vec2 base = center + (p - 0.5) * span;

  // Inspection channel views (no parallax distortion when viewing raw masks)
  if (isCloseup < 0.5 && uViewMode >= 1 && uViewMode <= 4) {
    vec3 data0 = textureLod(uData, clampUv(base), 0.0).rgb;
    if (uViewMode == 1) return data0;
    if (uViewMode == 2) return mix(vec3(0.04, 0.035, 0.055), vec3(1.0, 0.30, 0.46), data0.r);
    if (uViewMode == 3) return mix(vec3(0.04, 0.035, 0.055), vec3(0.24, 0.98, 0.56), data0.g);
    vec3 farC = vec3(0.04, 0.05, 0.14);
    vec3 midC = vec3(0.28, 0.46, 0.96);
    vec3 nearC = vec3(0.88, 0.96, 1.0);
    return data0.b < 0.55
      ? mix(farC, midC, data0.b / 0.55)
      : mix(midC, nearC, (data0.b - 0.55) / 0.45);
  }

  vec2 tilt = clamp(uAngle, vec2(-1.0), vec2(1.0)) * vec2(1.0, 0.76) * uParallax;
  // Subtle organic breathing drift keeps the planes alive even at rest
  vec2 drift = vec2(0.0024 * cos(2.0 * uPhase), 0.0017 * sin(3.0 * uPhase)) * min(1.0, uParallax);

  // Far background plane moves away from tilt
  vec2 farUV = base + tilt * 0.022 + drift;

  // Hero plane moves toward tilt + continuous Depth Anything V2 bas-relief
  vec2 nearProbe = clampUv(base - tilt * 0.015 - drift);
  vec3 relief = textureLod(uData, nearProbe, 0.0).rgb;
  vec2 midUV = base - tilt * (0.014 + (relief.b - 0.50) * 0.008) - drift;

  // Foreground pop-out plane (held flower / spider lilies / soap bubble & wand) floats closest
  vec2 fgUV = base - tilt * 0.034 - drift * 1.45;

  vec3 mMid = textureLod(uData, clampUv(midUV), 0.0).rgb;
  vec3 mFg = textureLod(uData, clampUv(fgUV), 0.0).rgb;

  float heroAlpha = smoothstep(0.14, 0.84, mMid.r);
  float fgAlpha = smoothstep(0.14, 0.84, mFg.g);

  // Hole-Fill X-Ray mode: vividly show exact pixels served by uDistant and uMiddle mip pyramids
  if (isCloseup < 0.5 && uViewMode == 5) {
    vec3 bgColor = revealed(uDistant, farUV);
    vec3 midColor = revealed(uMiddle, midUV);
    vec3 fgColor = textureLod(uArt, clampUv(fgUV), 0.0).rgb;
    float bgAlpha = textureLod(uDistant, clampUv(farUV), 0.0).a;
    float midVis = textureLod(uMiddle, clampUv(midUV), 0.0).a;
    float heroHole = (1.0 - bgAlpha) * (1.0 - heroAlpha) * (1.0 - fgAlpha);
    float fgHole = (1.0 - midVis) * heroAlpha * (1.0 - fgAlpha);

    vec3 comp = mix(bgColor, midColor, heroAlpha);
    comp = mix(comp, fgColor, fgAlpha);
    vec3 xray = comp * 0.38;
    xray = mix(xray, vec3(0.05, 0.94, 1.0), clamp(heroHole * 1.15, 0.0, 1.0));
    xray = mix(xray, vec3(1.0, 0.22, 0.62), clamp(fgHole * 1.15, 0.0, 1.0));
    return xray;
  }

  // Exact early-out culling: skip expensive 8-tap mip-pyramid walks under opaque layers (~65% less texture bandwidth)
  float bgWeight = (1.0 - heroAlpha) * (1.0 - fgAlpha);
  float midWeight = heroAlpha * (1.0 - fgAlpha);

  vec3 bgColor = vec3(0.0);
  if (bgWeight > 0.001) {
    bgColor = revealed(uDistant, farUV);
    bgColor = floatingMotes(bgColor, p, 0.92, 27.4, 0.42 * uFoil);
  }

  vec3 midColor = vec3(0.0);
  if (midWeight > 0.001) {
    midColor = revealed(uMiddle, midUV);
    float gA = pinGlint(midUV, uGlintA, 3.0);
    float gB = pinGlint(midUV, uGlintB, 4.0);
    float gC = pinGlint(midUV, uGlintC, 5.0);
    midColor += vec3(1.0, 0.96, 0.92) * (gA * 0.62 + gB * 0.52 + gC * 0.44) * uFoil;
  }

  vec3 fgColor = fgAlpha > 0.001 ? textureLod(uArt, clampUv(fgUV), 0.0).rgb : vec3(0.0);

  // Composite Far -> Hero -> Foreground
  vec3 c = mix(bgColor, midColor, heroAlpha);
  c = mix(c, fgColor, fgAlpha);

  // Tiny whisper of foreground floating pollen in front of the whole card
  c = floatingMotes(c, p, 1.55, 74.1, 0.24 * uFoil);

  // Apply 4-frequency enamel foil with depth-keyed rainbow tint
  float depthTint = mix(mMid.b, mFg.b, fgAlpha);
  float enamelWeight = (0.86 + isCloseup * 0.18 + fgAlpha * 0.16) * uFoil;
  return enamel(c, p, enamelWeight, 0.42 + depthTint * 0.95);
}

vec3 frontFace(vec2 p) {
  // Subtle overscan (0.935) keeps edges completely sealed even at full tilt
  float span = mix(1.0, 0.935, clamp(uParallax * 0.72, 0.0, 1.0));
  return printScene(p, vec2(0.5, 0.5), span, 0.0);
}

// Animated living close-up on the flipped back face (just like the reference cards!)
vec3 closeupBack(vec2 p) {
  float sweep = 0.5 - 0.5 * cos(uPhase * 2.0);
  vec2 pan = vec2(0.016 * sin(uPhase * 2.0), 0.014 * cos(uPhase * 2.0));
  vec2 anchor = clamp(uCloseupAnchor + pan, vec2(0.24), vec2(0.76));
  float span = 0.48 - 0.055 * sweep;
  return printScene(p, anchor, span, 1.0);
}

// Grounded 14-sample studio floor softbox contact shadow beneath the card's bottom edge,
// OR rich color-matched ambient art-blur studio backdrop in 4:5 social export mode (zero black/white void).
vec3 studioBackdrop(vec2 pos, vec2 dims) {
  if (uExportMode > 0.5) {
    vec2 screenUv = pos / uStudioSize;
    // Gently breathing slow parallax blur pulled straight from the card's own artwork
    vec2 blurUv = clamp((screenUv - 0.5) * 0.86 + 0.5 + uAngle * 0.025, vec2(0.02), vec2(0.98));
    vec3 blurLo = textureLod(uArt, blurUv, 5.4).rgb;
    vec3 blurHi = textureLod(uArt, clamp(screenUv + vec2(0.015 * sin(uPhase), 0.01 * cos(uPhase)), vec2(0.02), vec2(0.98)), 7.2).rgb;
    vec3 ambient = mix(blurLo, blurHi, 0.52);

    // Rich jewel-toned grading: slightly deepen & saturate so the bright 3D foil card pops off the background
    float luma = dot(ambient, vec3(0.299, 0.587, 0.114));
    ambient = mix(vec3(luma), ambient, 1.28);
    ambient = ambient * 0.46 + uSparkColor * 0.065;

    // Soft radial center glow behind card + gentle corner vignette (keeps edges rich, never pitch black)
    vec2 dp = (screenUv - 0.5) * vec2(1.0, uStudioSize.y / uStudioSize.x);
    float r = length(dp);
    ambient *= mix(1.18, 0.68, smoothstep(0.15, 0.95, r));
    ambient += uSparkColor * 0.10 * exp(-r * r * 3.8);

    // Subtle film micro-grain so H.264 never bands on smooth gradients
    float grain = (noise2(pos * 0.75 + uPhase * 7.0) - 0.5) * 0.018;
    ambient += grain;

    // Realistic soft shadow cast directly behind the floating 3D card onto the ambient backdrop
    vec2 shadowOffset = vec2(-uAngle.x * 26.0, 28.0 - uAngle.y * 16.0);
    vec2 sp = (pos - (uAxis + shadowOffset)) / (uPaperWidth * 1.03);
    float sd = sdCard(sp, dims);
    float dropShadow = smoothstep(0.14, -0.04, sd);
    ambient *= (1.0 - dropShadow * 0.52);

    return clamp(ambient, vec3(0.035), vec3(1.0));
  }
  vec3 whiteBase = vec3(1.0);
  vec2 dp = (pos - uStudioSize * 0.5) / 1350.0;
  float bgR = length(dp * vec2(0.85, 1.0));
  vec3 darkBase = mix(vec3(0.088, 0.080, 0.112), vec3(0.032, 0.029, 0.044), smoothstep(0.0, 1.15, bgR));
  darkBase += vec3(0.055, 0.028, 0.048) * exp(-bgR * bgR * 2.2);
  vec3 base = mix(darkBase, whiteBase, uTheme);

  // Project the card's lower edge onto the studio cyclorama floor
  vec3 foot = uAxes * vec3(0.0, dims.y * 0.495, 0.0) * uPaperWidth;
  vec3 along = uAxes[0] * uPaperWidth;

  float floorY = uAxis.y + uPaperWidth * dims.y * 0.565;
  float bottom = uAxis.y + foot.y;
  float lift = max(0.0, (floorY - bottom) * 0.58) + 26.0 * uRise;
  float spread = 1.0 + lift * 0.0045;

  vec2 mid = vec2(uAxis.x + foot.x * 0.72, floorY + foot.z * 0.082);
  vec2 axisFloor = vec2(along.x * 0.92, along.z * 0.09);
  vec2 offset = pos - mid;

  float scaleW = uPaperWidth / 640.0;
  float ambient = 0.105 * exp(-dot(offset / vec2(290.0 * scaleW, 34.0 * scaleW * spread),
                                   offset / vec2(290.0 * scaleW, 34.0 * scaleW * spread)));

  float occlusion = 0.0;
  for (int i = 0; i < 14; i++) {
    float u = (float(i) + 0.5) / 14.0 - 0.5;
    float altitude = max(0.0, lift - 0.72 * along.y * u);
    float s = 1.0 + altitude / (145.0 * max(0.4, scaleW));
    vec2 sigma = vec2(104.0 * scaleW * s, 14.0 * scaleW * s);
    vec2 d = (offset - u * axisFloor) / sigma;
    float weight = 1.0 - 2.65 * u * u;
    occlusion += weight * exp(-dot(d, d)) / (s * s);
  }

  float dim = (ambient + occlusion * 0.062) * (1.0 - 0.34 * uRise);
  vec3 lightShadow = base - dim * vec3(1.0, 0.976, 0.938);
  vec3 darkShadow = base * (1.0 - clamp(dim * 2.1, 0.0, 0.78));
  return mix(darkShadow, lightShadow, uTheme);
}

vec2 cameraPoint(vec2 coord, vec2 dims) {
  vec3 v = uAxes * vec3((coord - 0.5) * dims, DZ) * uPaperWidth;
  return uAxis + v.xy * FOCAL / (FOCAL - v.z);
}

vec3 lightPlay(vec2 pos, vec2 dims) {
  if (uFoil <= 0.01) return vec3(0.0);
  vec3 c = vec3(0.0);
  float scale = 752.0 / max(220.0, uPaperWidth);
  vec2 nearCorner = cameraPoint(vec2(0.045, 0.036), dims);
  vec2 farCorner = cameraPoint(vec2(0.955, 0.964), dims);
  if (uFlares.x > 0.002) {
    c += vec3(0.84, 0.96, 1.0) * cornerSparkle((pos - nearCorner) * scale) * 1.15 * uFlares.x * uFoil;
  }
  if (uFlares.y > 0.002) {
    c += vec3(1.0, 0.86, 0.56) * cornerSparkle((pos - farCorner) * scale) * 1.15 * uFlares.y * uFoil;
  }
  return c;
}

void main() {
  vec2 pos = vFrameUv * uStudioSize;
  vec2 dims = cardDims();

  // Exact ray-slab intersection against both faces (±DZ) AND the 3D card edge
  mat3 inv = transpose(uAxes);
  vec3 origin = inv * vec3(0.0, 0.0, FOCAL) / uPaperWidth;
  vec3 ray = inv * vec3((pos - uAxis) / FOCAL, -1.0);

  float side = origin.z >= 0.0 ? 1.0 : -1.0;
  float denom = abs(ray.z) < 1e-4 ? (ray.z >= 0.0 ? 1e-4 : -1e-4) : ray.z;
  vec2 planar = origin.xy + ray.xy * (side * DZ - origin.z) / denom;
  float d = sdCard(planar, dims);
  float aa = max(fwidth(d), 0.0014);

  bool hitFace = abs(ray.z) > 1e-3 && d < aa && side * ray.z < 0.0;
  vec3 c;

  if (hitFace) {
    vec2 p = planar / dims + 0.5;
    vec3 faceColor;

    if (side > 0.0) {
      faceColor = frontFace(p);
      faceColor = thinFoilLip(faceColor, p, dims);
      // Razor-sharp specular edge catch on the outer bevel
      float edge = 1.0 - smoothstep(0.0002, 0.0028, -d);
      float angleSpec = gauss(10.0 * (p.x + 0.62 * p.y + uAngle.x * 1.27 - 0.77));
      faceColor += vec3(0.88, 0.97, 1.0) * edge * (0.16 + 0.62 * angleSpec) * (0.45 + 0.55 * uFoil);
    } else {
      vec2 backP = vec2(1.0 - p.x, p.y);
      faceColor = thinFoilLip(closeupBack(backP), backP, dims);
      float edge = 1.0 - smoothstep(0.0002, 0.0028, -d);
      faceColor += vec3(0.88, 0.96, 1.0) * edge * 0.24;
    }

    // Skip expensive 14-sample floor shadow / backdrop blur on opaque interior card pixels
    if (d <= -aa) {
      c = faceColor;
    } else {
      vec3 bg = studioBackdrop(pos, dims);
      float coverage = 1.0 - smoothstep(-aa, aa, d);
      c = mix(bg, faceColor, coverage);
    }
  } else {
    c = studioBackdrop(pos, dims);
    // 3D extruded card edge with layered metallic cardstock fiber sheen
    vec3 halfBox = vec3(dims * 0.5, DZ);
    vec3 tA = (halfBox - origin) / ray;
    vec3 tB = (-halfBox - origin) / ray;
    vec3 mi = min(tA, tB);
    vec3 ma = max(tA, tB);
    float enter = max(mi.x, max(mi.y, mi.z));
    float leave = min(ma.x, min(ma.y, ma.z));
    vec3 at = origin + ray * enter;

    if (enter < leave && enter > 0.0 && sdCard(at.xy, dims) < 0.003) {
      float fiber = 0.45 + 0.55 * sin(at.z * 1880.0);
      c = mix(vec3(0.48, 0.58, 0.76), vec3(0.90, 0.83, 0.78), fiber) * (0.50 + 0.44 * cos(at.y * 6.0 + uPhase));
    }
  }

  // Optical lens star flares gleaming off the card corners at key angles
  if (side > 0.0 && uViewMode == 0) {
    c += lightPlay(pos, dims);
  }

  outColor = vec4(clamp(c, 0.0, 1.0), 1.0);
}
`,Te=Math.PI*2,K=3100,Y=1350;function be(t,a,i){const r=t.createShader(a);if(!r)throw new Error("Failed to create WebGL shader.");if(t.shaderSource(r,i),t.compileShader(r),!t.getShaderParameter(r,t.COMPILE_STATUS)){const o=t.getShaderInfoLog(r)??"Unknown shader error";throw t.deleteShader(r),new Error(`Shader compilation failed:
${o}`)}return r}function He(t){const a=be(t,t.VERTEX_SHADER,ke),i=be(t,t.FRAGMENT_SHADER,_e),r=t.createProgram();if(!r)throw new Error("Failed to create WebGL program.");if(t.attachShader(r,a),t.attachShader(r,i),t.linkProgram(r),t.deleteShader(a),t.deleteShader(i),!t.getProgramParameter(r,t.LINK_STATUS)){const o=t.getProgramInfoLog(r)??"Unknown link error";throw t.deleteProgram(r),new Error(`Program link failed:
${o}`)}return r}function Ee(t){return new Promise((a,i)=>{const r=new Image;r.crossOrigin="anonymous",r.decoding="async",r.onload=()=>a(r),r.onerror=()=>i(new Error(`Failed to load image: ${t}`)),r.src=t})}function Ae(t,a,i,r){const o=t.createTexture();if(!o)throw new Error("Failed to create WebGL texture.");return t.bindTexture(t.TEXTURE_2D,o),t.pixelStorei(t.UNPACK_FLIP_Y_WEBGL,0),t.pixelStorei(t.UNPACK_PREMULTIPLY_ALPHA_WEBGL,0),t.texImage2D(t.TEXTURE_2D,0,t.RGBA,t.RGBA,t.UNSIGNED_BYTE,a),t.texParameteri(t.TEXTURE_2D,t.TEXTURE_WRAP_S,t.CLAMP_TO_EDGE),t.texParameteri(t.TEXTURE_2D,t.TEXTURE_WRAP_T,t.CLAMP_TO_EDGE),t.texParameteri(t.TEXTURE_2D,t.TEXTURE_MAG_FILTER,t.LINEAR),i?(t.generateMipmap(t.TEXTURE_2D),t.texParameteri(t.TEXTURE_2D,t.TEXTURE_MIN_FILTER,t.LINEAR_MIPMAP_LINEAR)):t.texParameteri(t.TEXTURE_2D,t.TEXTURE_MIN_FILTER,t.LINEAR),t.pixelStorei(t.UNPACK_PREMULTIPLY_ALPHA_WEBGL,0),t.bindTexture(t.TEXTURE_2D,null),o}function we(t,a,i){const r=Math.PI/180,o=t*r,e=a*r,n=i*r,u=Math.cos(o),f=Math.sin(o),p=Math.cos(e),h=Math.sin(e),g=Math.cos(n),x=Math.sin(n);return new Float32Array([g*p,x*p,-h,g*h*f-x*u,x*h*f+g*u,p*f,g*h*u+x*f,x*h*u-g*f,p*u])}function Z(t,a,i){return Math.max(a,Math.min(i,t))}class Ce{canvas;gl;program;uniforms;vao;pyramidBuilder;artTex=null;dataTex=null;distantTex=null;middleTex=null;params;activeAsset=null;cardAspect=2/3;px=0;py=0;target=null;turnRaw=0;themeProgress=1;age=0;rafId=null;running=!1;lastTime=0;fpsSamples=[];lastTelemetryTime=0;onTelemetry;recordMode;onVisibilityChange;constructor(a,i,r,o){this.canvas=a,this.params={...i},this.themeProgress=i.theme==="light"?1:0,this.onTelemetry=r,this.recordMode=o?.recordMode??!1;const e=a.getContext("webgl2",{alpha:!1,antialias:!0,powerPreference:"high-performance",preserveDrawingBuffer:this.recordMode});if(!e)throw new Error("WebGL 2 is not available in this browser.");this.gl=e,this.program=He(e),this.vao=e.createVertexArray(),this.pyramidBuilder=new Se(e),e.useProgram(this.program),this.onVisibilityChange=()=>{this.running&&(document.hidden?this.rafId!==null&&(cancelAnimationFrame(this.rafId),this.rafId=null):this.rafId===null&&(this.lastTime=performance.now(),this.scheduleTick()))},document.addEventListener("visibilitychange",this.onVisibilityChange),this.uniforms={uArt:e.getUniformLocation(this.program,"uArt"),uData:e.getUniformLocation(this.program,"uData"),uDistant:e.getUniformLocation(this.program,"uDistant"),uMiddle:e.getUniformLocation(this.program,"uMiddle"),uAngle:e.getUniformLocation(this.program,"uAngle"),uPhase:e.getUniformLocation(this.program,"uPhase"),uTime:e.getUniformLocation(this.program,"uTime"),uParallax:e.getUniformLocation(this.program,"uParallax"),uFoil:e.getUniformLocation(this.program,"uFoil"),uViewMode:e.getUniformLocation(this.program,"uViewMode"),uFrameMode:e.getUniformLocation(this.program,"uFrameMode"),uTheme:e.getUniformLocation(this.program,"uTheme"),uExportMode:e.getUniformLocation(this.program,"uExportMode"),uStudioSize:e.getUniformLocation(this.program,"uStudioSize"),uAxes:e.getUniformLocation(this.program,"uAxes"),uAxis:e.getUniformLocation(this.program,"uAxis"),uPaperWidth:e.getUniformLocation(this.program,"uPaperWidth"),uCardAspect:e.getUniformLocation(this.program,"uCardAspect"),uRise:e.getUniformLocation(this.program,"uRise"),uFlares:e.getUniformLocation(this.program,"uFlares"),uCloseupAnchor:e.getUniformLocation(this.program,"uCloseupAnchor"),uGlintA:e.getUniformLocation(this.program,"uGlintA"),uGlintB:e.getUniformLocation(this.program,"uGlintB"),uGlintC:e.getUniformLocation(this.program,"uGlintC"),uSparkColor:e.getUniformLocation(this.program,"uSparkColor")},e.uniform1i(this.uniforms.uArt,0),e.uniform1i(this.uniforms.uData,1),e.uniform1i(this.uniforms.uDistant,2),e.uniform1i(this.uniforms.uMiddle,3)}async loadCard(a){const[i,r]=await Promise.all([Ee(a.artUrl),Ee(a.dataUrl)]);this.artTex&&this.gl.deleteTexture(this.artTex),this.dataTex&&this.gl.deleteTexture(this.dataTex),this.distantTex&&this.gl.deleteTexture(this.distantTex),this.middleTex&&this.gl.deleteTexture(this.middleTex),this.artTex=Ae(this.gl,i,!0),this.dataTex=Ae(this.gl,r,!1);const o=this.pyramidBuilder.build(this.artTex,this.dataTex,i.naturalWidth,i.naturalHeight);this.distantTex=o.distant,this.middleTex=o.middle,this.activeAsset=a,this.cardAspect=i.naturalHeight>0?i.naturalWidth/i.naturalHeight:a.aspect,this.renderFrame(performance.now())}setParams(a){this.params={...this.params,...a}}getCardScreenRect(){const a=this.canvas.getBoundingClientRect(),i=a.width/Math.max(1,a.height),r=this.computeStudioLayout(i),o=a.height/Y,e=r.paperWidth*o,n=r.paperWidth/Math.max(.4,this.cardAspect)*o;return{left:a.left+r.centerX*o-e*.5,top:a.top+r.centerY*o-n*.5,width:e,height:n}}setPointerTilt(a,i,r){r?this.target=[Z(a,-.98,.98),Z(i,-.94,.94)]:this.target=null}resize(){const a=this.gl,i=this.canvas.getBoundingClientRect(),r=Math.max(1,i.width),o=Math.max(1,i.height),e=Math.min(window.devicePixelRatio||1,2),n=a.getParameter(a.MAX_VIEWPORT_DIMS),u=Math.min(4096,n?Math.min(n[0],n[1]):4096),f=Math.sqrt(42e5/(r*o)),p=u/Math.max(r,o),h=Math.min(e,f,p),g=Math.max(1,Math.round(r*h)),x=Math.max(1,Math.round(o*h));(this.canvas.width!==g||this.canvas.height!==x)&&(this.canvas.width=g,this.canvas.height=x),a.viewport(0,0,a.drawingBufferWidth,a.drawingBufferHeight)}recordPose(a){const i=a*Te,r=.68*Math.sin(i),o=.34*Math.sin(2*i),e=-14.5*o,n=22*r,u=2.6*r+.7*Math.sin(i),f=n*Math.PI/180,p=e*Math.PI/180;return{x:r,y:o,pitch:e,yaw:n,roll:u,co:Math.cos(f),si:Math.sin(f),pitchRad:p,phase:i,flareNear:.92*Math.exp(-(((r-.37)/.075)**2)),flareFar:.86*Math.exp(-(((r+.48)/.072)**2))}}renderRecordFrame(a){const i=this.gl,r=Math.max(1,i.drawingBufferWidth),o=Math.max(1,i.drawingBufferHeight);i.viewport(0,0,r,o);const e=r/o,n=Y,u=Y*Math.max(.4,e),f=n*.86,p=u*.84,h=Math.min(p,f*this.cardAspect),g=u*.5,x=n*.5,R=this.recordPose(a),{x:V,y:c,pitch:M,yaw:C,roll:I,co:U,si:B,pitchRad:F,phase:X,flareNear:w,flareFar:E}=R,T=g+h*h/(4*K)*U*B,P=x-h*h/(2*K)*Math.sin(F)*U;if(i.useProgram(this.program),i.bindVertexArray(this.vao),this.artTex&&(i.activeTexture(i.TEXTURE0),i.bindTexture(i.TEXTURE_2D,this.artTex)),this.dataTex&&(i.activeTexture(i.TEXTURE1),i.bindTexture(i.TEXTURE_2D,this.dataTex)),this.distantTex&&(i.activeTexture(i.TEXTURE2),i.bindTexture(i.TEXTURE_2D,this.distantTex)),this.middleTex&&(i.activeTexture(i.TEXTURE3),i.bindTexture(i.TEXTURE_2D,this.middleTex)),i.uniform2f(this.uniforms.uAngle,V,c),i.uniform1f(this.uniforms.uPhase,X),i.uniform1f(this.uniforms.uTime,a*6),i.uniform1f(this.uniforms.uParallax,this.params.parallax),i.uniform1f(this.uniforms.uFoil,this.params.foil),i.uniform1i(this.uniforms.uViewMode,fe[this.params.viewMode]),i.uniform1i(this.uniforms.uFrameMode,pe[this.params.frameMode]),i.uniform1f(this.uniforms.uTheme,0),i.uniform1f(this.uniforms.uExportMode,1),i.uniform2f(this.uniforms.uStudioSize,u,n),i.uniformMatrix3fv(this.uniforms.uAxes,!1,we(M,C,I)),i.uniform2f(this.uniforms.uAxis,T,P),i.uniform1f(this.uniforms.uPaperWidth,h),i.uniform1f(this.uniforms.uCardAspect,this.cardAspect),i.uniform1f(this.uniforms.uRise,0),i.uniform2f(this.uniforms.uFlares,w,E),this.activeAsset){const[O,y]=this.activeAsset.closeupAnchor,[L,D,S]=this.activeAsset.glintPoints,[G,W,k]=this.activeAsset.sparkColor;i.uniform2f(this.uniforms.uCloseupAnchor,O,y),i.uniform2f(this.uniforms.uGlintA,L[0],L[1]),i.uniform2f(this.uniforms.uGlintB,D[0],D[1]),i.uniform2f(this.uniforms.uGlintC,S[0],S[1]),i.uniform3f(this.uniforms.uSparkColor,G,W,k)}i.drawArrays(i.TRIANGLES,0,3),i.finish()}scheduleTick(){const a=i=>{if(!this.running||document.hidden){this.rafId=null;return}this.renderFrame(i),this.rafId=requestAnimationFrame(a)};this.rafId=requestAnimationFrame(a)}start(){this.running=!0,!(this.rafId!==null||document.hidden)&&(this.lastTime=performance.now(),this.scheduleTick())}stop(){this.running=!1,this.rafId!==null&&(cancelAnimationFrame(this.rafId),this.rafId=null)}dispose(){this.stop(),document.removeEventListener("visibilitychange",this.onVisibilityChange),this.pyramidBuilder.dispose(),this.artTex&&this.gl.deleteTexture(this.artTex),this.dataTex&&this.gl.deleteTexture(this.dataTex),this.distantTex&&this.gl.deleteTexture(this.distantTex),this.middleTex&&this.gl.deleteTexture(this.middleTex),this.vao&&this.gl.deleteVertexArray(this.vao),this.gl.deleteProgram(this.program)}computeStudioLayout(a){const i=Y,r=Y*Math.max(.45,a),o=this.cardAspect>=.92?780:860,e=r*.68,n=Math.min(e,o*this.cardAspect),u=r*.5,f=i*.455;return{studioW:r,studioH:i,paperWidth:n,centerX:u,centerY:f}}renderFrame(a){const i=Z((a-this.lastTime)/1e3,.001,.06);this.lastTime=a,this.params.autoTilt||this.target!==null?this.age+=i:this.age+=i*.35;const r=this.target?this.target:this.params.autoTilt?[.46*Math.sin(.77*this.age+.33),.24*Math.cos(.91*this.age-.33)]:[0,0],o=1-Math.exp(-i*(this.target?14:6.7));this.px+=o*(r[0]-this.px),this.py+=o*(r[1]-this.py);const e=this.params.flipped?1:-1;this.turnRaw=Z(this.turnRaw+e*i/.76,0,1);const n=this.turnRaw**3*(10+this.turnRaw*(-15+6*this.turnRaw)),u=Math.sin(Math.PI*n),f=this.params.theme==="light"?1:0;this.themeProgress+=(f-this.themeProgress)*Math.min(1,i*8);const p=1-n*.18,h=this.px*p,g=this.py*p,x=-15*g,R=23*h-180*n,V=3.2*h+(this.params.autoTilt?1.03*Math.sin(this.age*.85-1.47):0),c=this.gl,M=Math.max(1,c.drawingBufferWidth),C=Math.max(1,c.drawingBufferHeight);c.viewport(0,0,M,C);const I=M/C,{studioW:U,studioH:B,paperWidth:F,centerX:X,centerY:w}=this.computeStudioLayout(I),E=F/640,T=F-58*E*u,P=R*Math.PI/180,O=x*Math.PI/180,y=Math.cos(P),L=Math.sin(P),D=this.params.autoTilt?7*E*Math.sin(this.age*1.4):0,S=X+T*T/(4*K)*y*L,G=w-22*E*u-D-T*T/(2*K)*Math.sin(O)*y,W=.88*Math.exp(-(((h-.37)/.075)**2)),k=.81*Math.exp(-(((h+.48)/.072)**2));c.useProgram(this.program),c.bindVertexArray(this.vao),this.artTex&&(c.activeTexture(c.TEXTURE0),c.bindTexture(c.TEXTURE_2D,this.artTex)),this.dataTex&&(c.activeTexture(c.TEXTURE1),c.bindTexture(c.TEXTURE_2D,this.dataTex)),this.distantTex&&(c.activeTexture(c.TEXTURE2),c.bindTexture(c.TEXTURE_2D,this.distantTex)),this.middleTex&&(c.activeTexture(c.TEXTURE3),c.bindTexture(c.TEXTURE_2D,this.middleTex));const A=this.age*Te/15;if(c.uniform2f(this.uniforms.uAngle,h,g),c.uniform1f(this.uniforms.uPhase,A),c.uniform1f(this.uniforms.uTime,this.age),c.uniform1f(this.uniforms.uParallax,this.params.parallax),c.uniform1f(this.uniforms.uFoil,this.params.foil),c.uniform1i(this.uniforms.uViewMode,fe[this.params.viewMode]),c.uniform1i(this.uniforms.uFrameMode,pe[this.params.frameMode]),c.uniform1f(this.uniforms.uTheme,this.themeProgress),c.uniform1f(this.uniforms.uExportMode,0),c.uniform2f(this.uniforms.uStudioSize,U,B),c.uniformMatrix3fv(this.uniforms.uAxes,!1,we(x,R,V)),c.uniform2f(this.uniforms.uAxis,S,G),c.uniform1f(this.uniforms.uPaperWidth,T),c.uniform1f(this.uniforms.uCardAspect,this.cardAspect),c.uniform1f(this.uniforms.uRise,u),c.uniform2f(this.uniforms.uFlares,W,k),this.activeAsset){const[N,_]=this.activeAsset.closeupAnchor,[b,H,q]=this.activeAsset.glintPoints,[v,$,J]=this.activeAsset.sparkColor;c.uniform2f(this.uniforms.uCloseupAnchor,N,_),c.uniform2f(this.uniforms.uGlintA,b[0],b[1]),c.uniform2f(this.uniforms.uGlintB,H[0],H[1]),c.uniform2f(this.uniforms.uGlintC,q[0],q[1]),c.uniform3f(this.uniforms.uSparkColor,v,$,J)}if(c.drawArrays(c.TRIANGLES,0,3),this.onTelemetry&&(this.fpsSamples.push(1/i),this.fpsSamples.length>20&&this.fpsSamples.shift(),a-this.lastTelemetryTime>90)){this.lastTelemetryTime=a;const N=this.fpsSamples.reduce((b,H)=>b+H,0)/this.fpsSamples.length,_=.79*.5+.52*.5-.695+.93*h-.42*g+.12*Math.sin(A);this.onTelemetry({angleX:h,angleY:g,foilBand:_,fps:Math.round(N)})}}}const ye=[{value:"card",label:"Card"},{value:"packed",label:"RGB Data"},{value:"channel-r",label:"R Hero",swatchClass:"swatch-r"},{value:"channel-g",label:"G Front",swatchClass:"swatch-g"},{value:"channel-b",label:"B Depth",swatchClass:"swatch-b"},{value:"hole-fill",label:"Hole Fill",swatchClass:"swatch-fill"}],Ve=[{value:"frameless",label:"Frameless"},{value:"holo",label:"Holo"},{value:"slab",label:"Slab"}];function d(t,a,i){const r=document.createElement(t);return a&&(r.className=a),i!==void 0&&(r.textContent=i),r}function Ie(t,a,i){if(a.length===0)throw new Error("At least one card asset is required.");let r=a.find(s=>s.id===i)??a[0];const o={parallax:1.2,foil:1,autoTilt:!0,viewMode:"card",frameMode:"holo",theme:"light",flipped:!1};document.body.dataset.theme=o.theme;const e=d("canvas","stage-canvas");e.setAttribute("aria-label",`${r.title} interactive holographic 3D trading card`),t.appendChild(e);const n=d("div","loading-state","Compiling WebGL 2 shader…");t.appendChild(n);const u=d("div","hud"),f=d("div","hud-top"),p=d("header","specimen"),h=d("p","specimen-eyebrow");h.appendChild(d("span","specimen-dot"));const g=document.createTextNode(`${r.series} · ${r.number}`);h.appendChild(g);const x=d("h1","specimen-title",r.title),R=d("p","specimen-sub",r.subtitle);p.append(h,x,R);const V=new Map;if(a.length>1){const s=d("div","card-switcher");s.setAttribute("role","group"),s.setAttribute("aria-label","Switch card artwork");for(const l of a){const m=d("button","switch-btn",l.title);m.type="button",m.setAttribute("aria-pressed",String(l.id===r.id)),m.addEventListener("click",()=>ae(l)),V.set(l.id,m),s.appendChild(m)}p.appendChild(s)}const c=d("div","top-actions"),M=d("div","telemetry-pill"),C=d("strong","","0.00, 0.00"),I=d("strong","","0.00"),U=d("strong","","60"),B=d("span","","tilt ");B.appendChild(C);const F=d("span","","foil v ");F.appendChild(I);const X=d("span","","fps ");X.appendChild(U),M.append(B,F,X);const w=d("button","icon-btn","Flip Card");w.type="button",w.setAttribute("aria-pressed",String(o.flipped));const E=d("button","icon-btn","Orbit");E.type="button",E.setAttribute("aria-pressed",String(o.autoTilt));const T=d("button","icon-btn",o.theme==="light"?"Dark":"Light");T.type="button",T.setAttribute("aria-pressed",String(o.theme==="dark")),c.append(M,w,E,T),f.append(p,c);const P=d("div","hud-bottom"),O=d("div","hint-line","Move pointer to tilt · Click or F to flip · ←/→ switch cards · 1–6 layers"),y=d("div","dock");y.setAttribute("role","toolbar"),y.setAttribute("aria-label","Card shader controls");const L=new Map,D=d("div","seg-group");for(const s of ye){const l=d("button","seg-btn");l.type="button",l.setAttribute("aria-pressed",String(o.viewMode===s.value)),s.swatchClass&&l.appendChild(d("span",`swatch ${s.swatchClass}`)),l.appendChild(document.createTextNode(s.label)),l.addEventListener("click",()=>$(s.value)),L.set(s.value,l),D.appendChild(l)}const S=new Map,G=d("div","seg-group");for(const s of Ve){const l=d("button","seg-btn",s.label);l.type="button",l.setAttribute("aria-pressed",String(o.frameMode===s.value)),l.addEventListener("click",()=>J(s.value)),S.set(s.value,l),G.appendChild(l)}const W=d("div","sliders"),k=d("label","slider-control");k.appendChild(document.createTextNode("Depth"));const A=document.createElement("input");A.type="range",A.min="0",A.max="2.4",A.step="0.05",A.value=String(o.parallax);const N=d("output","",`${o.parallax.toFixed(2)}×`);k.append(A,N);const _=d("label","slider-control");_.appendChild(document.createTextNode("Foil"));const b=document.createElement("input");b.type="range",b.min="0",b.max="1.8",b.step="0.05",b.value=String(o.foil);const H=d("output","",o.foil.toFixed(2));_.append(b,H),W.append(k,_),y.append(D,G,W),P.append(O,y),u.append(f,P),t.appendChild(u);const q=s=>{C.textContent=`${s.angleX.toFixed(2)}, ${s.angleY.toFixed(2)}`,I.textContent=s.foilBand.toFixed(2),U.textContent=String(s.fps)};let v;try{v=new Ce(e,o,q)}catch(s){n.classList.add("hidden");const l=d("div","error-banner"),m=d("div","error-card",s instanceof Error?s.message:"Unable to initialize WebGL 2.");return l.appendChild(m),t.appendChild(l),()=>{}}const $=s=>{o.viewMode=s,v.setParams({viewMode:s});for(const[l,m]of L.entries())m.setAttribute("aria-pressed",String(l===s))},J=s=>{o.frameMode=s,v.setParams({frameMode:s});for(const[l,m]of S.entries())m.setAttribute("aria-pressed",String(l===s))},Q=()=>{o.flipped=!o.flipped,v.setParams({flipped:o.flipped}),w.setAttribute("aria-pressed",String(o.flipped)),w.textContent=o.flipped?"Show Front":"Flip Card"},ie=()=>{o.autoTilt=!o.autoTilt,v.setParams({autoTilt:o.autoTilt}),E.setAttribute("aria-pressed",String(o.autoTilt))},Ue=()=>{o.theme=o.theme==="dark"?"light":"dark",document.body.dataset.theme=o.theme,v.setParams({theme:o.theme}),T.setAttribute("aria-pressed",String(o.theme==="dark")),T.textContent=o.theme==="light"?"Dark":"Light"},ae=s=>{if(s.id!==r.id){r=s,g.nodeValue=`${s.series} · ${s.number}`,x.textContent=s.title,R.textContent=s.subtitle,e.setAttribute("aria-label",`${s.title} interactive holographic 3D trading card`);for(const[l,m]of V.entries())m.setAttribute("aria-pressed",String(l===s.id));n.classList.remove("hidden"),n.textContent="Loading card…",v.loadCard(s).then(()=>{n.classList.add("hidden")}).catch(l=>{n.textContent=l instanceof Error?l.message:"Failed to load card textures."})}};w.addEventListener("click",Q),E.addEventListener("click",ie),T.addEventListener("click",Ue),A.addEventListener("input",()=>{const s=Number(A.value);o.parallax=s,N.textContent=`${s.toFixed(2)}×`,v.setParams({parallax:s})}),b.addEventListener("input",()=>{const s=Number(b.value);o.foil=s,H.textContent=s.toFixed(2),v.setParams({foil:s})});let re=0,oe=0,se=0;const ne=(s,l)=>{const m=v.getCardScreenRect(),z=m.width*.25,j=m.height*.25,Fe=(s-(m.left-z))/Math.max(1,m.width+z*2)*2-1,Pe=(l-(m.top-j))/Math.max(1,m.height+j*2)*2-1;v.setPointerTilt(Fe,Pe,!0)},ce=s=>ne(s.clientX,s.clientY),le=s=>{re=s.clientX,oe=s.clientY,se=performance.now(),ne(s.clientX,s.clientY)},de=s=>{const l=Math.hypot(s.clientX-re,s.clientY-oe),m=performance.now()-se;l<8&&m<320&&Q(),s.pointerType!=="mouse"&&v.setPointerTilt(0,0,!1)},ue=()=>v.setPointerTilt(0,0,!1),he=s=>{if(!(s.target instanceof HTMLInputElement)){if(s.key==="f"||s.key==="F"||s.key===" ")s.preventDefault(),Q();else if(s.key==="o"||s.key==="O")ie();else if(s.key==="ArrowRight"||s.key==="ArrowLeft"){if(a.length>1){s.preventDefault();const l=a.findIndex(j=>j.id===r.id),m=s.key==="ArrowRight"?1:-1,z=a[(l+m+a.length)%a.length];z&&ae(z)}}else if(s.key>="1"&&s.key<="6"){const l=Number(s.key)-1,m=ye[l];m&&$(m.value)}}},ee=()=>v.resize(),me=new ResizeObserver(ee);return me.observe(e),e.addEventListener("pointermove",ce),e.addEventListener("pointerdown",le),e.addEventListener("pointerup",de),e.addEventListener("pointerleave",ue),window.addEventListener("keydown",he),window.addEventListener("resize",ee),v.resize(),v.loadCard(r).then(()=>{n.classList.add("hidden"),v.start()}).catch(s=>{n.textContent=s instanceof Error?s.message:"Failed to load card textures."}),()=>{me.disconnect(),e.removeEventListener("pointermove",ce),e.removeEventListener("pointerdown",le),e.removeEventListener("pointerup",de),e.removeEventListener("pointerleave",ue),window.removeEventListener("keydown",he),window.removeEventListener("resize",ee),v.dispose()}}function Re(t){return/^(https?:|data:|blob:)/.test(t)?t:t.startsWith("/")?`.${t}`:t}async function Be(){const t=await fetch("./cards/cards.json",{cache:"no-store"});if(!t.ok)throw new Error(`Could not load ./cards/cards.json (HTTP ${t.status}).`);const a=await t.json();if(!Array.isArray(a.cards))throw new Error('Invalid ./cards/cards.json: expected a "cards" array.');return{...a,cards:a.cards.map(i=>({...i,artUrl:Re(i.artUrl),dataUrl:Re(i.dataUrl)}))}}function Me(t,a){const i=document.createElement("div");i.className="error-banner";const r=document.createElement("div");r.className="error-card",r.textContent=a,i.appendChild(r),t.appendChild(i)}async function Xe(){const t=document.getElementById("app");if(!t)throw new Error("Root element #app not found.");let a;try{a=await Be()}catch(o){Me(t,o instanceof Error?o.message:"Failed to load /cards/cards.json.");return}if(a.cards.length===0){Me(t,"No cards configured yet. Add artwork + packed RGB data PNG entries to public/cards/cards.json.");return}const i=new URLSearchParams(window.location.search);if(i.get("record")==="1"){document.body.style.background="#000";const o=i.get("card")??a.defaultCard??a.cards[0].id,e=a.cards.find(p=>p.id===o)??a.cards[0],n=document.createElement("canvas");n.className="stage-canvas",n.style.cursor="default",t.appendChild(n);const u=new Ce(n,{parallax:1.38,foil:1.12,autoTilt:!1,viewMode:"card",frameMode:"holo",theme:"dark",flipped:!1},void 0,{recordMode:!0}),f=u.loadCard(e).then(()=>(u.resize(),u.renderRecordFrame(0),{width:n.width,height:n.height,aspect:e.aspect,id:e.id}));window.__cardRecorder={ready:f,renderLoopFrame:p=>{u.renderRecordFrame(p)}};return}const r=i.get("card")??a.defaultCard??a.cards[0].id;Ie(t,a.cards,r)}Xe();
