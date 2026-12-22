import { CardRenderer, type TelemetrySnapshot } from '../gl/cardRenderer';
import type { CardAsset, CardParams, FrameMode, ViewMode } from '../types/card';

interface ModeOption<T extends string> {
  value: T;
  label: string;
  swatchClass?: string;
}

const VIEW_MODES: ModeOption<ViewMode>[] = [
  { value: 'card', label: 'Card' },
  { value: 'packed', label: 'RGB Data' },
  { value: 'channel-r', label: 'R Hero', swatchClass: 'swatch-r' },
  { value: 'channel-g', label: 'G Front', swatchClass: 'swatch-g' },
  { value: 'channel-b', label: 'B Depth', swatchClass: 'swatch-b' },
  { value: 'hole-fill', label: 'Hole Fill', swatchClass: 'swatch-fill' },
];

const FRAME_MODES: ModeOption<FrameMode>[] = [
  { value: 'frameless', label: 'Frameless' },
  { value: 'holo', label: 'Holo' },
  { value: 'slab', label: 'Slab' },
];

function createElement<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className?: string,
  text?: string,
): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (text !== undefined) el.textContent = text;
  return el;
}

export function mountStudio(root: HTMLElement, cards: CardAsset[], initialId?: string): () => void {
  if (cards.length === 0) {
    throw new Error('At least one card asset is required.');
  }
  let activeCard = cards.find((c) => c.id === initialId) ?? cards[0];

  const state: CardParams = {
    parallax: 1.2,
    foil: 1.0,
    autoTilt: true,
    viewMode: 'card',
    frameMode: 'holo',
    theme: 'light',
    flipped: false,
  };

  document.body.dataset.theme = state.theme;

  const canvas = createElement('canvas', 'stage-canvas');
  canvas.setAttribute('aria-label', `${activeCard.title} interactive holographic 3D trading card`);
  root.appendChild(canvas);

  const loading = createElement('div', 'loading-state', 'Compiling WebGL 2 shader…');
  root.appendChild(loading);

  const hud = createElement('div', 'hud');
  const hudTop = createElement('div', 'hud-top');

  // Top-left specimen header
  const specimen = createElement('header', 'specimen');
  const eyebrow = createElement('p', 'specimen-eyebrow');
  eyebrow.appendChild(createElement('span', 'specimen-dot'));
  const eyebrowText = document.createTextNode(`${activeCard.series} · ${activeCard.number}`);
  eyebrow.appendChild(eyebrowText);
  const title = createElement('h1', 'specimen-title', activeCard.title);
  const sub = createElement('p', 'specimen-sub', activeCard.subtitle);
  specimen.append(eyebrow, title, sub);

  const cardButtons = new Map<string, HTMLButtonElement>();
  if (cards.length > 1) {
    const switcher = createElement('div', 'card-switcher');
    switcher.setAttribute('role', 'group');
    switcher.setAttribute('aria-label', 'Switch card artwork');
    for (const card of cards) {
      const btn = createElement('button', 'switch-btn', card.title);
      btn.type = 'button';
      btn.setAttribute('aria-pressed', String(card.id === activeCard.id));
      btn.addEventListener('click', () => selectCard(card));
      cardButtons.set(card.id, btn);
      switcher.appendChild(btn);
    }
    specimen.appendChild(switcher);
  }

  // Top-right telemetry + flip + theme
  const topActions = createElement('div', 'top-actions');
  const telemetry = createElement('div', 'telemetry-pill');
  const tiltVal = createElement('strong', '', '0.00, 0.00');
  const foilVal = createElement('strong', '', '0.00');
  const fpsVal = createElement('strong', '', '60');
  const tiltWrap = createElement('span', '', 'tilt ');
  tiltWrap.appendChild(tiltVal);
  const foilWrap = createElement('span', '', 'foil v ');
  foilWrap.appendChild(foilVal);
  const fpsWrap = createElement('span', '', 'fps ');
  fpsWrap.appendChild(fpsVal);
  telemetry.append(tiltWrap, foilWrap, fpsWrap);

  const flipBtn = createElement('button', 'icon-btn', 'Flip Card');
  flipBtn.type = 'button';
  flipBtn.setAttribute('aria-pressed', String(state.flipped));

  const orbitBtn = createElement('button', 'icon-btn', 'Orbit');
  orbitBtn.type = 'button';
  orbitBtn.setAttribute('aria-pressed', String(state.autoTilt));

  const themeBtn = createElement('button', 'icon-btn', state.theme === 'light' ? 'Dark' : 'Light');
  themeBtn.type = 'button';
  themeBtn.setAttribute('aria-pressed', String(state.theme === 'dark'));

  topActions.append(telemetry, flipBtn, orbitBtn, themeBtn);
  hudTop.append(specimen, topActions);

  // Bottom dock
  const hudBottom = createElement('div', 'hud-bottom');
  const hint = createElement(
    'div',
    'hint-line',
    'Move pointer to tilt · Click or F to flip · ←/→ switch cards · 1–6 layers',
  );
  const dock = createElement('div', 'dock');
  dock.setAttribute('role', 'toolbar');
  dock.setAttribute('aria-label', 'Card shader controls');

  const viewButtons = new Map<ViewMode, HTMLButtonElement>();
  const viewGroup = createElement('div', 'seg-group');
  for (const mode of VIEW_MODES) {
    const btn = createElement('button', 'seg-btn');
    btn.type = 'button';
    btn.setAttribute('aria-pressed', String(state.viewMode === mode.value));
    if (mode.swatchClass) {
      btn.appendChild(createElement('span', `swatch ${mode.swatchClass}`));
    }
    btn.appendChild(document.createTextNode(mode.label));
    btn.addEventListener('click', () => setViewMode(mode.value));
    viewButtons.set(mode.value, btn);
    viewGroup.appendChild(btn);
  }

  const frameButtons = new Map<FrameMode, HTMLButtonElement>();
  const frameGroup = createElement('div', 'seg-group');
  for (const mode of FRAME_MODES) {
    const btn = createElement('button', 'seg-btn', mode.label);
    btn.type = 'button';
    btn.setAttribute('aria-pressed', String(state.frameMode === mode.value));
    btn.addEventListener('click', () => setFrameMode(mode.value));
    frameButtons.set(mode.value, btn);
    frameGroup.appendChild(btn);
  }

  const sliders = createElement('div', 'sliders');

  const parallaxLabel = createElement('label', 'slider-control');
  parallaxLabel.appendChild(document.createTextNode('Depth'));
  const parallaxInput = document.createElement('input');
  parallaxInput.type = 'range';
  parallaxInput.min = '0';
  parallaxInput.max = '2.4';
  parallaxInput.step = '0.05';
  parallaxInput.value = String(state.parallax);
  const parallaxOut = createElement('output', '', `${state.parallax.toFixed(2)}×`);
  parallaxLabel.append(parallaxInput, parallaxOut);

  const foilLabel = createElement('label', 'slider-control');
  foilLabel.appendChild(document.createTextNode('Foil'));
  const foilInput = document.createElement('input');
  foilInput.type = 'range';
  foilInput.min = '0';
  foilInput.max = '1.8';
  foilInput.step = '0.05';
  foilInput.value = String(state.foil);
  const foilOut = createElement('output', '', state.foil.toFixed(2));
  foilLabel.append(foilInput, foilOut);

  sliders.append(parallaxLabel, foilLabel);
  dock.append(viewGroup, frameGroup, sliders);
  hudBottom.append(hint, dock);
  hud.append(hudTop, hudBottom);
  root.appendChild(hud);

  const onTelemetry = (snap: TelemetrySnapshot) => {
    tiltVal.textContent = `${snap.angleX.toFixed(2)}, ${snap.angleY.toFixed(2)}`;
    foilVal.textContent = snap.foilBand.toFixed(2);
    fpsVal.textContent = String(snap.fps);
  };

  let renderer: CardRenderer;
  try {
    renderer = new CardRenderer(canvas, state, onTelemetry);
  } catch (err) {
    loading.classList.add('hidden');
    const banner = createElement('div', 'error-banner');
    const card = createElement(
      'div',
      'error-card',
      err instanceof Error ? err.message : 'Unable to initialize WebGL 2.',
    );
    banner.appendChild(card);
    root.appendChild(banner);
    return () => {};
  }

  const setViewMode = (mode: ViewMode) => {
    state.viewMode = mode;
    renderer.setParams({ viewMode: mode });
    for (const [key, btn] of viewButtons.entries()) {
      btn.setAttribute('aria-pressed', String(key === mode));
    }
  };

  const setFrameMode = (mode: FrameMode) => {
    state.frameMode = mode;
    renderer.setParams({ frameMode: mode });
    for (const [key, btn] of frameButtons.entries()) {
      btn.setAttribute('aria-pressed', String(key === mode));
    }
  };

  const toggleFlip = () => {
    state.flipped = !state.flipped;
    renderer.setParams({ flipped: state.flipped });
    flipBtn.setAttribute('aria-pressed', String(state.flipped));
    flipBtn.textContent = state.flipped ? 'Show Front' : 'Flip Card';
  };

  const toggleOrbit = () => {
    state.autoTilt = !state.autoTilt;
    renderer.setParams({ autoTilt: state.autoTilt });
    orbitBtn.setAttribute('aria-pressed', String(state.autoTilt));
  };

  const toggleTheme = () => {
    state.theme = state.theme === 'dark' ? 'light' : 'dark';
    document.body.dataset.theme = state.theme;
    renderer.setParams({ theme: state.theme });
    themeBtn.setAttribute('aria-pressed', String(state.theme === 'dark'));
    themeBtn.textContent = state.theme === 'light' ? 'Dark' : 'Light';
  };

  const selectCard = (card: CardAsset) => {
    if (card.id === activeCard.id) return;
    activeCard = card;
    eyebrowText.nodeValue = `${card.series} · ${card.number}`;
    title.textContent = card.title;
    sub.textContent = card.subtitle;
    canvas.setAttribute('aria-label', `${card.title} interactive holographic 3D trading card`);
    for (const [id, btn] of cardButtons.entries()) {
      btn.setAttribute('aria-pressed', String(id === card.id));
    }
    loading.classList.remove('hidden');
    loading.textContent = 'Loading card…';
    renderer
      .loadCard(card)
      .then(() => {
        loading.classList.add('hidden');
      })
      .catch((err) => {
        loading.textContent = err instanceof Error ? err.message : 'Failed to load card textures.';
      });
  };

  flipBtn.addEventListener('click', toggleFlip);
  orbitBtn.addEventListener('click', toggleOrbit);
  themeBtn.addEventListener('click', toggleTheme);

  parallaxInput.addEventListener('input', () => {
    const val = Number(parallaxInput.value);
    state.parallax = val;
    parallaxOut.textContent = `${val.toFixed(2)}×`;
    renderer.setParams({ parallax: val });
  });

  foilInput.addEventListener('input', () => {
    const val = Number(foilInput.value);
    state.foil = val;
    foilOut.textContent = val.toFixed(2);
    renderer.setParams({ foil: val });
  });

  // Pointer & touch tilt tracking
  let pointerDownX = 0;
  let pointerDownY = 0;
  let pointerDownAt = 0;

  const updatePointerTilt = (clientX: number, clientY: number) => {
    const card = renderer.getCardScreenRect();
    // Map across the physical card rect (with small forgiving outer halo) so tilting feels immediate & tactile
    const padX = card.width * 0.25;
    const padY = card.height * 0.25;
    const nx = ((clientX - (card.left - padX)) / Math.max(1, card.width + padX * 2)) * 2 - 1;
    const ny = ((clientY - (card.top - padY)) / Math.max(1, card.height + padY * 2)) * 2 - 1;
    renderer.setPointerTilt(nx, ny, true);
  };

  const onPointerMove = (e: PointerEvent) => updatePointerTilt(e.clientX, e.clientY);
  const onPointerDown = (e: PointerEvent) => {
    pointerDownX = e.clientX;
    pointerDownY = e.clientY;
    pointerDownAt = performance.now();
    updatePointerTilt(e.clientX, e.clientY);
  };
  const onPointerUp = (e: PointerEvent) => {
    const moved = Math.hypot(e.clientX - pointerDownX, e.clientY - pointerDownY);
    const elapsed = performance.now() - pointerDownAt;
    if (moved < 8 && elapsed < 320) {
      toggleFlip();
    }
    if (e.pointerType !== 'mouse') {
      renderer.setPointerTilt(0, 0, false);
    }
  };
  const onPointerLeave = () => renderer.setPointerTilt(0, 0, false);

  const onKeyDown = (e: KeyboardEvent) => {
    if (e.target instanceof HTMLInputElement) return;
    if (e.key === 'f' || e.key === 'F' || e.key === ' ') {
      e.preventDefault();
      toggleFlip();
    } else if (e.key === 'o' || e.key === 'O') {
      toggleOrbit();
    } else if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
      if (cards.length > 1) {
        e.preventDefault();
        const cur = cards.findIndex((c) => c.id === activeCard.id);
        const delta = e.key === 'ArrowRight' ? 1 : -1;
        const next = cards[(cur + delta + cards.length) % cards.length];
        if (next) selectCard(next);
      }
    } else if (e.key >= '1' && e.key <= '6') {
      const idx = Number(e.key) - 1;
      const mode = VIEW_MODES[idx];
      if (mode) setViewMode(mode.value);
    }
  };

  const onResize = () => renderer.resize();
  const resizeObserver = new ResizeObserver(onResize);
  resizeObserver.observe(canvas);

  canvas.addEventListener('pointermove', onPointerMove);
  canvas.addEventListener('pointerdown', onPointerDown);
  canvas.addEventListener('pointerup', onPointerUp);
  canvas.addEventListener('pointerleave', onPointerLeave);
  window.addEventListener('keydown', onKeyDown);
  window.addEventListener('resize', onResize);

  renderer.resize();
  renderer
    .loadCard(activeCard)
    .then(() => {
      loading.classList.add('hidden');
      renderer.start();
    })
    .catch((err) => {
      loading.textContent = err instanceof Error ? err.message : 'Failed to load card textures.';
    });

  return () => {
    resizeObserver.disconnect();
    canvas.removeEventListener('pointermove', onPointerMove);
    canvas.removeEventListener('pointerdown', onPointerDown);
    canvas.removeEventListener('pointerup', onPointerUp);
    canvas.removeEventListener('pointerleave', onPointerLeave);
    window.removeEventListener('keydown', onKeyDown);
    window.removeEventListener('resize', onResize);
    renderer.dispose();
  };
}
