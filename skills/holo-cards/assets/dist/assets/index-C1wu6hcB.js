(function(){const a=document.createElement("link").relList;if(a&&a.supports&&a.supports("modulepreload"))return;for(const r of document.querySelectorAll('link[rel="modulepreload"]'))o(r);new MutationObserver(r=>{for(const t of r)if(t.type==="childList")for(const n of t.addedNodes)n.tagName==="LINK"&&n.rel==="modulepreload"&&o(n)}).observe(document,{childList:!0,subtree:!0});function i(r){const t={};return r.integrity&&(t.integrity=r.integrity),r.referrerPolicy&&(t.referrerPolicy=r.referrerPolicy),r.crossOrigin==="use-credentials"?t.credentials="include":r.crossOrigin==="anonymous"?t.credentials="omit":t.credentials="same-origin",t}function o(r){if(r.ep)return;r.ep=!0;const t=i(r);fetch(r.href,t)}})();const Z={frameless:0,holo:1,slab:2},$=`#version 300 es
precision highp float;
out vec2 vUv;
void main() {
  vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  vUv = p;
  gl_Position = vec4(2.0 * p - 1.0, 0.0, 1.0);
}
`,xe=`#version 300 es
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
`,Te=`#version 300 es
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
`;function J(e,a,i){const o=e.createShader(a);if(!o)throw new Error("Failed to create pyramid shader.");if(e.shaderSource(o,i),e.compileShader(o),!e.getShaderParameter(o,e.COMPILE_STATUS)){const r=e.getShaderInfoLog(o)??"unknown error";throw e.deleteShader(o),new Error(`Pyramid shader compile error:
${r}`)}return o}function Q(e,a,i){const o=J(e,e.VERTEX_SHADER,a),r=J(e,e.FRAGMENT_SHADER,i),t=e.createProgram();if(!t)throw new Error("Failed to create pyramid program.");if(e.attachShader(t,o),e.attachShader(t,r),e.linkProgram(t),e.deleteShader(o),e.deleteShader(r),!e.getProgramParameter(t,e.LINK_STATUS)){const n=e.getProgramInfoLog(t)??"unknown error";throw e.deleteProgram(t),new Error(`Pyramid program link error:
${n}`)}return t}function z(e,a,i,o,r,t){const n=e.createTexture();if(!n)throw new Error("Failed to allocate pyramid texture.");return e.bindTexture(e.TEXTURE_2D,n),e.texImage2D(e.TEXTURE_2D,0,o,a,i,0,r,e.UNSIGNED_BYTE,null),e.texParameteri(e.TEXTURE_2D,e.TEXTURE_WRAP_S,e.CLAMP_TO_EDGE),e.texParameteri(e.TEXTURE_2D,e.TEXTURE_WRAP_T,e.CLAMP_TO_EDGE),e.texParameteri(e.TEXTURE_2D,e.TEXTURE_MAG_FILTER,e.LINEAR),e.texParameteri(e.TEXTURE_2D,e.TEXTURE_MIN_FILTER,t?e.LINEAR_MIPMAP_LINEAR:e.LINEAR),e.bindTexture(e.TEXTURE_2D,null),n}class be{gl;progH;progV;fbo;vao;uHData;uHTexel;uHRadiusHero;uHRadiusFg;uVArt;uVDilatedH;uVTexel;uVRadiusHero;uVRadiusFg;constructor(a){this.gl=a,this.progH=Q(a,$,xe),this.progV=Q(a,$,Te);const i=a.createFramebuffer();if(!i)throw new Error("Failed to create pyramid FBO.");this.fbo=i,this.vao=a.createVertexArray(),this.uHData=a.getUniformLocation(this.progH,"uData"),this.uHTexel=a.getUniformLocation(this.progH,"uTexel"),this.uHRadiusHero=a.getUniformLocation(this.progH,"uRadiusHero"),this.uHRadiusFg=a.getUniformLocation(this.progH,"uRadiusFg"),this.uVArt=a.getUniformLocation(this.progV,"uArt"),this.uVDilatedH=a.getUniformLocation(this.progV,"uDilatedH"),this.uVTexel=a.getUniformLocation(this.progV,"uTexel"),this.uVRadiusHero=a.getUniformLocation(this.progV,"uRadiusHero"),this.uVRadiusFg=a.getUniformLocation(this.progV,"uRadiusFg")}build(a,i,o,r){const t=this.gl,n=Math.min(16,Math.max(2,Math.round(o/260))),s=Math.min(16,Math.max(2,Math.round(o/280))),u=z(t,o,r,t.RGBA8,t.RGBA,!1),d=z(t,o,r,t.RGBA8,t.RGBA,!0),l=z(t,o,r,t.RGBA8,t.RGBA,!0);return t.bindFramebuffer(t.FRAMEBUFFER,this.fbo),t.bindVertexArray(this.vao),t.viewport(0,0,o,r),t.framebufferTexture2D(t.FRAMEBUFFER,t.COLOR_ATTACHMENT0,t.TEXTURE_2D,u,0),t.framebufferTexture2D(t.FRAMEBUFFER,t.COLOR_ATTACHMENT1,t.TEXTURE_2D,null,0),t.drawBuffers([t.COLOR_ATTACHMENT0]),t.useProgram(this.progH),t.activeTexture(t.TEXTURE0),t.bindTexture(t.TEXTURE_2D,i),t.uniform1i(this.uHData,0),t.uniform2f(this.uHTexel,1/o,1/r),t.uniform1i(this.uHRadiusHero,n),t.uniform1i(this.uHRadiusFg,s),t.drawArrays(t.TRIANGLES,0,3),t.framebufferTexture2D(t.FRAMEBUFFER,t.COLOR_ATTACHMENT0,t.TEXTURE_2D,d,0),t.framebufferTexture2D(t.FRAMEBUFFER,t.COLOR_ATTACHMENT1,t.TEXTURE_2D,l,0),t.drawBuffers([t.COLOR_ATTACHMENT0,t.COLOR_ATTACHMENT1]),t.useProgram(this.progV),t.activeTexture(t.TEXTURE0),t.bindTexture(t.TEXTURE_2D,a),t.uniform1i(this.uVArt,0),t.activeTexture(t.TEXTURE1),t.bindTexture(t.TEXTURE_2D,u),t.uniform1i(this.uVDilatedH,1),t.uniform2f(this.uVTexel,1/o,1/r),t.uniform1i(this.uVRadiusHero,n),t.uniform1i(this.uVRadiusFg,s),t.drawArrays(t.TRIANGLES,0,3),t.framebufferTexture2D(t.FRAMEBUFFER,t.COLOR_ATTACHMENT0,t.TEXTURE_2D,null,0),t.framebufferTexture2D(t.FRAMEBUFFER,t.COLOR_ATTACHMENT1,t.TEXTURE_2D,null,0),t.bindFramebuffer(t.FRAMEBUFFER,null),t.deleteTexture(u),t.bindTexture(t.TEXTURE_2D,d),t.generateMipmap(t.TEXTURE_2D),t.bindTexture(t.TEXTURE_2D,l),t.generateMipmap(t.TEXTURE_2D),t.bindTexture(t.TEXTURE_2D,null),{distant:d,middle:l}}dispose(){this.gl.deleteFramebuffer(this.fbo),this.vao&&this.gl.deleteVertexArray(this.vao),this.gl.deleteProgram(this.progH),this.gl.deleteProgram(this.progV)}}const Ee=`#version 300 es
precision highp float;

out vec2 vFrameUv;

void main() {
  vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  // Top-left (0,0) -> bottom-right (1,1) in studio camera coordinates
  vFrameUv = vec2(p.x, 1.0 - p.y);
  gl_Position = vec4(2.0 * p - 1.0, 0.0, 1.0);
}
`,Ae=`#version 300 es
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
  if (uExportMode > 0.5 && uTheme < 0.5) {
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
  if (side > 0.0) {
    c += lightPlay(pos, dims);
  }

  outColor = vec4(clamp(c, 0.0, 1.0), 1.0);
}
`,ee=Math.PI*2,C=3100,E=1350;function te(e,a,i){const o=e.createShader(a);if(!o)throw new Error("Failed to create WebGL shader.");if(e.shaderSource(o,i),e.compileShader(o),!e.getShaderParameter(o,e.COMPILE_STATUS)){const r=e.getShaderInfoLog(o)??"Unknown shader error";throw e.deleteShader(o),new Error(`Shader compilation failed:
${r}`)}return o}function ye(e){const a=te(e,e.VERTEX_SHADER,Ee),i=te(e,e.FRAGMENT_SHADER,Ae),o=e.createProgram();if(!o)throw new Error("Failed to create WebGL program.");if(e.attachShader(o,a),e.attachShader(o,i),e.linkProgram(o),e.deleteShader(a),e.deleteShader(i),!e.getProgramParameter(o,e.LINK_STATUS)){const r=e.getProgramInfoLog(o)??"Unknown link error";throw e.deleteProgram(o),new Error(`Program link failed:
${r}`)}return o}function Re(e){return new Promise((a,i)=>{const o=new Image;o.crossOrigin="anonymous",o.decoding="async",o.onload=()=>a(o),o.onerror=()=>i(new Error(`Failed to load image: ${e}`)),o.src=e})}async function we(e){const a=await fetch(e);if(!a.ok||!a.body)throw new Error("Card surface unavailable");const i=a.body.pipeThrough(new DecompressionStream("gzip"));return new Uint8Array(await new Response(i).arrayBuffer())}function ie(e,a,i,o){const r=e.createTexture();if(!r)throw new Error("Failed to create WebGL texture.");if(e.bindTexture(e.TEXTURE_2D,r),e.pixelStorei(e.UNPACK_FLIP_Y_WEBGL,0),e.pixelStorei(e.UNPACK_PREMULTIPLY_ALPHA_WEBGL,0),a instanceof HTMLImageElement)e.texImage2D(e.TEXTURE_2D,0,e.RGBA,e.RGBA,e.UNSIGNED_BYTE,a);else{const{width:t,height:n,pixels:s}=a;if(s.length!==t*n*4)throw new Error("Invalid card surface");e.texImage2D(e.TEXTURE_2D,0,e.RGBA,t,n,0,e.RGBA,e.UNSIGNED_BYTE,s)}return e.texParameteri(e.TEXTURE_2D,e.TEXTURE_WRAP_S,e.CLAMP_TO_EDGE),e.texParameteri(e.TEXTURE_2D,e.TEXTURE_WRAP_T,e.CLAMP_TO_EDGE),e.texParameteri(e.TEXTURE_2D,e.TEXTURE_MAG_FILTER,e.LINEAR),i?(e.generateMipmap(e.TEXTURE_2D),e.texParameteri(e.TEXTURE_2D,e.TEXTURE_MIN_FILTER,e.LINEAR_MIPMAP_LINEAR)):e.texParameteri(e.TEXTURE_2D,e.TEXTURE_MIN_FILTER,e.LINEAR),e.pixelStorei(e.UNPACK_PREMULTIPLY_ALPHA_WEBGL,0),e.bindTexture(e.TEXTURE_2D,null),r}function re(e,a,i){const o=Math.PI/180,r=e*o,t=a*o,n=i*o,s=Math.cos(r),u=Math.sin(r),d=Math.cos(t),l=Math.sin(t),f=Math.cos(n),h=Math.sin(n);return new Float32Array([f*d,h*d,-l,f*l*u-h*s,h*l*u+f*s,d*u,f*l*s+h*u,h*l*s-f*u,d*s])}function D(e,a,i){return Math.max(a,Math.min(i,e))}class Ue{canvas;gl;program;uniforms;vao;pyramidBuilder;artTex=null;dataTex=null;distantTex=null;middleTex=null;params;activeAsset=null;cardAspect=2/3;px=0;py=0;target=null;turnRaw=0;themeProgress=1;age=0;rafId=null;running=!1;lastTime=0;recordMode;onVisibilityChange;constructor(a,i,o){this.canvas=a,this.params={...i},this.themeProgress=i.theme==="light"?1:0,this.recordMode=o?.recordMode??!1;const r=a.getContext("webgl2",{alpha:!1,antialias:!0,powerPreference:"high-performance",preserveDrawingBuffer:this.recordMode});if(!r)throw new Error("WebGL 2 is not available in this browser.");this.gl=r,this.program=ye(r),this.vao=r.createVertexArray(),this.pyramidBuilder=new be(r),r.useProgram(this.program),this.onVisibilityChange=()=>{this.running&&(document.hidden?this.rafId!==null&&(cancelAnimationFrame(this.rafId),this.rafId=null):this.rafId===null&&(this.lastTime=performance.now(),this.scheduleTick()))},document.addEventListener("visibilitychange",this.onVisibilityChange),this.uniforms={uArt:r.getUniformLocation(this.program,"uArt"),uData:r.getUniformLocation(this.program,"uData"),uDistant:r.getUniformLocation(this.program,"uDistant"),uMiddle:r.getUniformLocation(this.program,"uMiddle"),uAngle:r.getUniformLocation(this.program,"uAngle"),uPhase:r.getUniformLocation(this.program,"uPhase"),uTime:r.getUniformLocation(this.program,"uTime"),uParallax:r.getUniformLocation(this.program,"uParallax"),uFoil:r.getUniformLocation(this.program,"uFoil"),uFrameMode:r.getUniformLocation(this.program,"uFrameMode"),uTheme:r.getUniformLocation(this.program,"uTheme"),uExportMode:r.getUniformLocation(this.program,"uExportMode"),uStudioSize:r.getUniformLocation(this.program,"uStudioSize"),uAxes:r.getUniformLocation(this.program,"uAxes"),uAxis:r.getUniformLocation(this.program,"uAxis"),uPaperWidth:r.getUniformLocation(this.program,"uPaperWidth"),uCardAspect:r.getUniformLocation(this.program,"uCardAspect"),uRise:r.getUniformLocation(this.program,"uRise"),uFlares:r.getUniformLocation(this.program,"uFlares"),uCloseupAnchor:r.getUniformLocation(this.program,"uCloseupAnchor"),uGlintA:r.getUniformLocation(this.program,"uGlintA"),uGlintB:r.getUniformLocation(this.program,"uGlintB"),uGlintC:r.getUniformLocation(this.program,"uGlintC"),uSparkColor:r.getUniformLocation(this.program,"uSparkColor")},r.uniform1i(this.uniforms.uArt,0),r.uniform1i(this.uniforms.uData,1),r.uniform1i(this.uniforms.uDistant,2),r.uniform1i(this.uniforms.uMiddle,3)}async loadCard(a){const[i,o]=await Promise.all([Re(a.artUrl),we(a.surfaceUrl)]);this.artTex&&this.gl.deleteTexture(this.artTex),this.dataTex&&this.gl.deleteTexture(this.dataTex),this.distantTex&&this.gl.deleteTexture(this.distantTex),this.middleTex&&this.gl.deleteTexture(this.middleTex),this.artTex=ie(this.gl,i,!0),this.dataTex=ie(this.gl,{width:i.naturalWidth,height:i.naturalHeight,pixels:o},!1);const r=this.pyramidBuilder.build(this.artTex,this.dataTex,i.naturalWidth,i.naturalHeight);this.distantTex=r.distant,this.middleTex=r.middle,this.activeAsset=a,this.cardAspect=i.naturalHeight>0?i.naturalWidth/i.naturalHeight:a.aspect,this.renderFrame(performance.now())}setParams(a){this.params={...this.params,...a}}getCardScreenRect(){const a=this.canvas.getBoundingClientRect(),i=a.width/Math.max(1,a.height),o=this.computeStudioLayout(i),r=a.height/E,t=o.paperWidth*r,n=o.paperWidth/Math.max(.4,this.cardAspect)*r;return{left:a.left+o.centerX*r-t*.5,top:a.top+o.centerY*r-n*.5,width:t,height:n}}setPointerTilt(a,i,o){o?this.target=[D(a,-.98,.98),D(i,-.94,.94)]:this.target=null}resize(){const a=this.gl,i=this.canvas.getBoundingClientRect(),o=Math.max(1,i.width),r=Math.max(1,i.height),t=Math.min(window.devicePixelRatio||1,2),n=a.getParameter(a.MAX_VIEWPORT_DIMS),s=Math.min(4096,n?Math.min(n[0],n[1]):4096),u=Math.sqrt(42e5/(o*r)),d=s/Math.max(o,r),l=Math.min(t,u,d),f=Math.max(1,Math.round(o*l)),h=Math.max(1,Math.round(r*l));(this.canvas.width!==f||this.canvas.height!==h)&&(this.canvas.width=f,this.canvas.height=h),a.viewport(0,0,a.drawingBufferWidth,a.drawingBufferHeight)}recordPose(a){const i=a*ee,o=.68*Math.sin(i),r=.34*Math.sin(2*i),t=-14.5*r,n=22*o,s=2.6*o+.7*Math.sin(i),u=n*Math.PI/180,d=t*Math.PI/180;return{x:o,y:r,pitch:t,yaw:n,roll:s,co:Math.cos(u),si:Math.sin(u),pitchRad:d,phase:i,flareNear:.92*Math.exp(-(((o-.37)/.075)**2)),flareFar:.86*Math.exp(-(((o+.48)/.072)**2))}}renderRecordFrame(a){const i=this.gl,o=Math.max(1,i.drawingBufferWidth),r=Math.max(1,i.drawingBufferHeight);i.viewport(0,0,o,r);const t=o/r,n=E,s=E*Math.max(.4,t),u=n*.86,d=s*.84,l=Math.min(d,u*this.cardAspect),f=s*.5,h=n*.5,v=this.recordPose(a),{x:H,y:c,pitch:A,yaw:y,roll:I,co:R,si:X,pitchRad:w,phase:B,flareNear:G,flareFar:b}=v,g=f+l*l/(4*C)*R*X,U=h-l*l/(2*C)*Math.sin(w)*R;if(i.useProgram(this.program),i.bindVertexArray(this.vao),this.artTex&&(i.activeTexture(i.TEXTURE0),i.bindTexture(i.TEXTURE_2D,this.artTex)),this.dataTex&&(i.activeTexture(i.TEXTURE1),i.bindTexture(i.TEXTURE_2D,this.dataTex)),this.distantTex&&(i.activeTexture(i.TEXTURE2),i.bindTexture(i.TEXTURE_2D,this.distantTex)),this.middleTex&&(i.activeTexture(i.TEXTURE3),i.bindTexture(i.TEXTURE_2D,this.middleTex)),i.uniform2f(this.uniforms.uAngle,H,c),i.uniform1f(this.uniforms.uPhase,B),i.uniform1f(this.uniforms.uTime,a*6),i.uniform1f(this.uniforms.uParallax,this.params.parallax),i.uniform1f(this.uniforms.uFoil,this.params.foil),i.uniform1i(this.uniforms.uFrameMode,Z[this.params.frameMode]),i.uniform1f(this.uniforms.uTheme,0),i.uniform1f(this.uniforms.uExportMode,1),i.uniform2f(this.uniforms.uStudioSize,s,n),i.uniformMatrix3fv(this.uniforms.uAxes,!1,re(A,y,I)),i.uniform2f(this.uniforms.uAxis,g,U),i.uniform1f(this.uniforms.uPaperWidth,l),i.uniform1f(this.uniforms.uCardAspect,this.cardAspect),i.uniform1f(this.uniforms.uRise,0),i.uniform2f(this.uniforms.uFlares,G,b),this.activeAsset){const[W,P]=this.activeAsset.closeupAnchor,[M,F,S]=this.activeAsset.glintPoints,[V,O,N]=this.activeAsset.sparkColor;i.uniform2f(this.uniforms.uCloseupAnchor,W,P),i.uniform2f(this.uniforms.uGlintA,M[0],M[1]),i.uniform2f(this.uniforms.uGlintB,F[0],F[1]),i.uniform2f(this.uniforms.uGlintC,S[0],S[1]),i.uniform3f(this.uniforms.uSparkColor,V,O,N)}i.drawArrays(i.TRIANGLES,0,3),i.finish()}scheduleTick(){const a=i=>{if(!this.running||document.hidden){this.rafId=null;return}this.renderFrame(i),this.rafId=requestAnimationFrame(a)};this.rafId=requestAnimationFrame(a)}start(){this.running=!0,!(this.rafId!==null||document.hidden)&&(this.lastTime=performance.now(),this.scheduleTick())}stop(){this.running=!1,this.rafId!==null&&(cancelAnimationFrame(this.rafId),this.rafId=null)}dispose(){this.stop(),document.removeEventListener("visibilitychange",this.onVisibilityChange),this.pyramidBuilder.dispose(),this.artTex&&this.gl.deleteTexture(this.artTex),this.dataTex&&this.gl.deleteTexture(this.dataTex),this.distantTex&&this.gl.deleteTexture(this.distantTex),this.middleTex&&this.gl.deleteTexture(this.middleTex),this.vao&&this.gl.deleteVertexArray(this.vao),this.gl.deleteProgram(this.program)}computeStudioLayout(a){const i=E,o=E*a,r=i*.82,t=o*.84,n=Math.min(t,r*this.cardAspect),s=o*.5,u=i*.5;return{studioW:o,studioH:i,paperWidth:n,centerX:s,centerY:u}}renderFrame(a){const i=D((a-this.lastTime)/1e3,.001,.06);this.lastTime=a,this.params.autoTilt||this.target!==null?this.age+=i:this.age+=i*.35;const o=this.target?this.target:this.params.autoTilt?[.46*Math.sin(.77*this.age+.33),.24*Math.cos(.91*this.age-.33)]:[0,0],r=1-Math.exp(-i*(this.target?14:6.7));this.px+=r*(o[0]-this.px),this.py+=r*(o[1]-this.py);const t=this.params.flipped?1:-1;this.turnRaw=D(this.turnRaw+t*i/.76,0,1);const n=this.turnRaw**3*(10+this.turnRaw*(-15+6*this.turnRaw)),s=Math.sin(Math.PI*n),u=this.params.theme==="light"?1:0;this.themeProgress=u;const d=1-n*.18,l=this.px*d,f=this.py*d,h=-15*f,v=23*l-180*n,H=3.2*l+(this.params.autoTilt?1.03*Math.sin(this.age*.85-1.47):0),c=this.gl,A=Math.max(1,c.drawingBufferWidth),y=Math.max(1,c.drawingBufferHeight);c.viewport(0,0,A,y);const I=A/y,{studioW:R,studioH:X,paperWidth:w,centerX:B,centerY:G}=this.computeStudioLayout(I),b=w/640,g=w-58*b*s,U=v*Math.PI/180,W=h*Math.PI/180,P=Math.cos(U),M=Math.sin(U),F=this.params.autoTilt?7*b*Math.sin(this.age*1.4):0,S=B+g*g/(4*C)*P*M,V=G-22*b*s-F-g*g/(2*C)*Math.sin(W)*P,O=.88*Math.exp(-(((l-.37)/.075)**2)),N=.81*Math.exp(-(((l+.48)/.072)**2));c.useProgram(this.program),c.bindVertexArray(this.vao),this.artTex&&(c.activeTexture(c.TEXTURE0),c.bindTexture(c.TEXTURE_2D,this.artTex)),this.dataTex&&(c.activeTexture(c.TEXTURE1),c.bindTexture(c.TEXTURE_2D,this.dataTex)),this.distantTex&&(c.activeTexture(c.TEXTURE2),c.bindTexture(c.TEXTURE_2D,this.distantTex)),this.middleTex&&(c.activeTexture(c.TEXTURE3),c.bindTexture(c.TEXTURE_2D,this.middleTex));const he=this.age*ee/15;if(c.uniform2f(this.uniforms.uAngle,l,f),c.uniform1f(this.uniforms.uPhase,he),c.uniform1f(this.uniforms.uTime,this.age),c.uniform1f(this.uniforms.uParallax,this.params.parallax),c.uniform1f(this.uniforms.uFoil,this.params.foil),c.uniform1i(this.uniforms.uFrameMode,Z[this.params.frameMode]),c.uniform1f(this.uniforms.uTheme,this.themeProgress),c.uniform1f(this.uniforms.uExportMode,1),c.uniform2f(this.uniforms.uStudioSize,R,X),c.uniformMatrix3fv(this.uniforms.uAxes,!1,re(h,v,H)),c.uniform2f(this.uniforms.uAxis,S,V),c.uniform1f(this.uniforms.uPaperWidth,g),c.uniform1f(this.uniforms.uCardAspect,this.cardAspect),c.uniform1f(this.uniforms.uRise,s),c.uniform2f(this.uniforms.uFlares,O,N),this.activeAsset){const[fe,me]=this.activeAsset.closeupAnchor,[Y,K,j]=this.activeAsset.glintPoints,[pe,ve,ge]=this.activeAsset.sparkColor;c.uniform2f(this.uniforms.uCloseupAnchor,fe,me),c.uniform2f(this.uniforms.uGlintA,Y[0],Y[1]),c.uniform2f(this.uniforms.uGlintB,K[0],K[1]),c.uniform2f(this.uniforms.uGlintC,j[0],j[1]),c.uniform3f(this.uniforms.uSparkColor,pe,ve,ge)}c.drawArrays(c.TRIANGLES,0,3)}}const m=document.querySelector("canvas"),L=document.querySelector("video"),ae=document.querySelector("#open"),p=document.querySelector("dialog"),q=document.querySelector("#save"),x=document.querySelector("#share"),k=document.querySelector("[role=status]"),oe=[...document.querySelectorAll("[data-format]")],se=matchMedia("(prefers-reduced-motion: reduce)"),ne=document.querySelector("#controls"),ce=[...document.querySelectorAll("[data-bg]")],_=new URLSearchParams(location.search).get("record")==="1";let T=!1;function de(e,a){return T?e[a+"-white"]:e[a]}function le(e,a){const i="holo-cards:background";try{T=localStorage.getItem(i)==="white"}catch{}ne.style.setProperty("--tint","rgb("+e.sparkColor.map(r=>Math.round(r*255)).join(",")+")");function o(){document.body.classList.toggle("white",T);for(const r of ce)r.setAttribute("aria-pressed",String(r.dataset.bg===(T?"white":"art")));a()}for(const r of ce)r.onclick=()=>{T=r.dataset.bg==="white";try{localStorage.setItem(i,r.dataset.bg)}catch{}o()};o(),ne.hidden=!1}function ue(e){try{return!!navigator.share&&!!navigator.canShare?.({files:[e]})}catch{return!1}}function Pe(e){const a=ue(new File(["mp4"],"card.mp4",{type:"video/mp4"}));let i=matchMedia("(orientation: portrait)").matches?"story":"feed",o=null,r;async function t(n){r?.abort(),o=null,i=n;for(const l of oe)l.setAttribute("aria-pressed",String(l.dataset.format===i));const s=de(e,i),u=s.split("/").pop();if(q.href=s,q.download=u,k.textContent="",!a)return;r=new AbortController;const{signal:d}=r;x.hidden=!1,x.disabled=!0,x.textContent="Preparing…";try{const l=await fetch(q.href,{signal:d});if(!l.ok)throw new Error("Video unavailable");const f=await l.blob();if(d.aborted)return;const h=new File([f],u,{type:"video/mp4"});if(!h.size||!ue(h))throw new Error("Cannot share this video");o=h,x.textContent="Share video",x.disabled=!1}catch{if(d.aborted)return;x.hidden=!0,k.textContent="Download the video to share it from your device."}}x.onclick=async()=>{if(!o)return;k.textContent="";const n=o;try{await navigator.share({files:[n]}),o===n&&p.close()}catch(s){o===n&&!(s instanceof DOMException&&s.name==="AbortError")&&(k.textContent="Sharing is unavailable. Download the video and post it from your device.")}};for(const n of oe)n.onclick=()=>{const s=n.dataset.format;(s==="feed"||s==="story")&&i!==s&&t(s)};ae.onclick=()=>{p.showModal(),t(i)},p.querySelector("#close").onclick=()=>p.close(),p.onclick=n=>{const s=p.getBoundingClientRect();(n.clientX<s.left||n.clientX>s.right||n.clientY<s.top||n.clientY>s.bottom)&&p.close()},p.onclose=()=>{r?.abort(),o=null},ae.hidden=!1}async function Me(e){let a;const i=()=>{a?.dispose(),m.hidden=!0,L.hidden=!1,L.poster=e.artUrl,e.videos&&!_&&le(e,()=>{L.src=de(e.videos,"feed"),se.matches||L.play().catch(()=>{})})};try{if(a=new Ue(m,{frameMode:"holo",theme:"dark",parallax:1.2,foil:1,autoTilt:!se.matches,flipped:!1},{recordMode:_}),a.resize(),_){a.setParams({parallax:1.38,foil:1.12,autoTilt:!1});const s=a.loadCard(e).then(()=>{a.renderRecordFrame(0),m.style.transition="none",m.classList.add("ready")});Object.assign(window,{__cardRecorder:{ready:s,renderLoopFrame:u=>a.renderRecordFrame(u)}});return}le(e,()=>a.setParams({theme:T?"light":"dark"})),await a.loadCard(e)}catch(s){console.warn("Using video playback",s),i();return}m.addEventListener("webglcontextlost",i,{once:!0}),new ResizeObserver(()=>a.resize()).observe(m),a.start(),m.classList.add("ready");let o=null;function r(s){const{left:u,top:d,width:l,height:f}=a.getCardScreenRect(),h=(s.clientX-u)/l-.5,v=(s.clientY-d)/f-.5;a.setPointerTilt(h/.75,v/.75,!!o||Math.abs(h)<.6&&Math.abs(v)<.6)}function t(){o=null,a.setPointerTilt(0,0,!1)}function n(){const s=m.getAttribute("aria-pressed")!=="true";a.setParams({flipped:s}),m.setAttribute("aria-pressed",String(s))}m.onpointerdown=s=>{if(!s.isPrimary||s.button!==0)return;const{left:u,top:d,width:l,height:f}=a.getCardScreenRect();s.clientX<u||s.clientX>u+l||s.clientY<d||s.clientY>d+f||(m.setPointerCapture(s.pointerId),o=s,r(s))},m.onpointermove=r,m.onpointerup=s=>{o?.pointerId===s.pointerId&&(Math.hypot(s.clientX-o.clientX,s.clientY-o.clientY)<8&&s.timeStamp-o.timeStamp<350&&n(),t())},m.onpointercancel=m.onpointerleave=t,window.addEventListener("keydown",s=>{p.open||s.repeat||s.metaKey||s.ctrlKey||s.altKey||(s.key.toLowerCase()==="f"||(s.target===m||s.target===document.body)&&["Enter"," "].includes(s.key))&&(s.preventDefault(),n())})}async function Fe(){const e=await fetch("./cards/cards.json",{cache:"no-store"});if(!e.ok)throw new Error("Card list unavailable");const{cards:a,defaultCard:i}=await e.json();if(!a.length)throw new Error("No cards available");const o=new URL(location.href),r=o.searchParams.get("card")||i,t=a.find(n=>n.id===r)||a[0];document.title=t.title,m.setAttribute("aria-label","Flip "+t.title),_||(t.videos&&Pe(t.videos),a.length>1&&window.addEventListener("keydown",n=>{if(p.open||n.metaKey||n.altKey||n.ctrlKey||n.key!=="ArrowLeft"&&n.key!=="ArrowRight")return;const s=n.key==="ArrowLeft"?-1:1,u=a[(a.indexOf(t)+s+a.length)%a.length];o.searchParams.set("card",u.id),location.assign(o)})),await Me(t)}Fe().catch(e=>{console.error(e),document.querySelector("main").textContent="This card could not be loaded."});
