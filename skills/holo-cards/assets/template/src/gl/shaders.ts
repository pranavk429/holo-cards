export const VERTEX_SHADER = /* glsl */ `#version 300 es
precision highp float;

out vec2 vFrameUv;

void main() {
  vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  // Top-left (0,0) -> bottom-right (1,1) in studio camera coordinates
  vFrameUv = vec2(p.x, 1.0 - p.y);
  gl_Position = vec4(2.0 * p - 1.0, 0.0, 1.0);
}
`;

export const FRAGMENT_SHADER = /* glsl */ `#version 300 es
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
`;
