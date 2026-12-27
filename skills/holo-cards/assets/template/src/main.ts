import { CardRenderer } from './gl/cardRenderer';
import type { CardAsset } from './types/card';
import './style.css';

const canvas = document.querySelector<HTMLCanvasElement>('canvas')!;
const video = document.querySelector<HTMLVideoElement>('video')!;
const open = document.querySelector<HTMLButtonElement>('#open')!;
const dialog = document.querySelector<HTMLDialogElement>('dialog')!;
const save = document.querySelector<HTMLAnchorElement>('#save')!;
const share = document.querySelector<HTMLButtonElement>('#share')!;
const status = document.querySelector<HTMLElement>('[role=status]')!;
const formats = [...document.querySelectorAll<HTMLButtonElement>('[data-format]')];
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');

const controls = document.querySelector<HTMLElement>('#controls')!;
const swatches = [...document.querySelectorAll<HTMLButtonElement>('[data-bg]')];
const recording = new URLSearchParams(location.search).get('record') === '1';
type Format = 'feed' | 'story';
let white = false;

function videoUrl(videos: NonNullable<CardAsset['videos']>, format: Format) {
  return white ? videos[(format + '-white') as 'feed-white' | 'story-white'] : videos[format];
}

function enableBackgrounds(card: CardAsset, apply: () => void) {
  const key = 'holo-cards:background';
  try { white = localStorage.getItem(key) === 'white'; } catch { /* Storage is optional. */ }
  controls.style.setProperty('--tint', 'rgb(' + card.sparkColor.map(c => Math.round(c * 255)).join(',') + ')');
  function update() {
    document.body.classList.toggle('white', white);
    for (const button of swatches) {
      button.setAttribute('aria-pressed', String(button.dataset.bg === (white ? 'white' : 'art')));
    }
    apply();
  }
  for (const button of swatches) {
    button.onclick = () => {
      white = button.dataset.bg === 'white';
      try { localStorage.setItem(key, button.dataset.bg!); } catch { /* Use the current tab only. */ }
      update();
    };
  }
  update();
  controls.hidden = false;
}

function canShare(file: File) {
  try {
    return !!navigator.share && !!navigator.canShare?.({ files: [file] });
  } catch {
    return false;
  }
}

function enableSharing(videos: NonNullable<CardAsset['videos']>) {
  const supportsFiles = canShare(new File(['mp4'], 'card.mp4', { type: 'video/mp4' }));
  let format: Format = matchMedia('(orientation: portrait)').matches ? 'story' : 'feed';
  let file: File | null = null;
  let pending: AbortController | undefined;

  async function select(next: Format) {
    pending?.abort();
    file = null;
    format = next;
    for (const choice of formats) {
      choice.setAttribute('aria-pressed', String(choice.dataset.format === format));
    }
    const url = videoUrl(videos, format);
    const filename = url.split('/').pop()!;
    save.href = url;
    save.download = filename;
    status.textContent = '';
    if (!supportsFiles) return;

    // Prepare the file before the share tap, so the OS receives a user gesture.
    pending = new AbortController();
    const { signal } = pending;
    share.hidden = false;
    share.disabled = true;
    share.textContent = 'Preparing…';
    try {
      const response = await fetch(save.href, { signal });
      if (!response.ok) throw new Error('Video unavailable');
      const blob = await response.blob();
      if (signal.aborted) return;
      const candidate = new File([blob], filename, { type: 'video/mp4' });
      if (!candidate.size || !canShare(candidate)) throw new Error('Cannot share this video');
      file = candidate;
      share.textContent = 'Share video';
      share.disabled = false;
    } catch {
      if (signal.aborted) return;
      share.hidden = true;
      status.textContent = 'Download the video to share it from your device.';
    }
  }

  share.onclick = async () => {
    if (!file) return;
    status.textContent = '';
    const current = file;
    try {
      await navigator.share({ files: [current] });
      if (file === current) dialog.close();
    } catch (error) {
      if (file === current && !(error instanceof DOMException && error.name === 'AbortError')) {
        status.textContent = 'Sharing is unavailable. Download the video and post it from your device.';
      }
    }
  };
  for (const choice of formats) {
    choice.onclick = () => {
      const next = choice.dataset.format;
      if ((next === 'feed' || next === 'story') && format !== next) void select(next);
    };
  }
  open.onclick = () => {
    dialog.showModal();
    select(format);
  };
  dialog.querySelector<HTMLButtonElement>('#close')!.onclick = () => dialog.close();
  dialog.onclick = event => {
    const rect = dialog.getBoundingClientRect();
    if (event.clientX < rect.left || event.clientX > rect.right ||
        event.clientY < rect.top || event.clientY > rect.bottom) dialog.close();
  };
  dialog.onclose = () => {
    pending?.abort();
    file = null;
  };
  open.hidden = false;
}

async function display(card: CardAsset) {
  let renderer: CardRenderer;
  const fallback = () => {
    renderer?.dispose();
    canvas.hidden = true;
    video.hidden = false;
    video.poster = card.artUrl;
    if (card.videos && !recording) {
      enableBackgrounds(card, () => {
        video.src = videoUrl(card.videos!, 'feed');
        if (!reducedMotion.matches) void video.play().catch(() => {});
      });
    }
  };
  try {
    renderer = new CardRenderer(canvas, {
      frameMode: 'holo', theme: 'dark',
      parallax: 1.2, foil: 1, autoTilt: !reducedMotion.matches, flipped: false
    }, {recordMode: recording});
    renderer.resize();
    if (recording) {
      renderer.setParams({parallax: 1.38, foil: 1.12, autoTilt: false});
      const ready = renderer.loadCard(card).then(() => {
        renderer.renderRecordFrame(0);
        canvas.style.transition = 'none';
        canvas.classList.add('ready');
      });
      Object.assign(window, {__cardRecorder: {
        ready, renderLoopFrame: (u: number) => renderer.renderRecordFrame(u),
      }});
      return;
    }
    enableBackgrounds(card, () => renderer.setParams({ theme: white ? 'light' : 'dark' }));
    await renderer.loadCard(card);
  } catch (error) {
    console.warn('Using video playback', error);
    fallback();
    return;
  }
  canvas.addEventListener('webglcontextlost', fallback, { once: true });
  new ResizeObserver(() => renderer.resize()).observe(canvas);
  renderer.start();
  canvas.classList.add('ready');

  let down: PointerEvent | null = null;
  function tilt(event: PointerEvent) {
    const { left, top, width, height } = renderer.getCardScreenRect();
    const x = (event.clientX - left) / width - .5;
    const y = (event.clientY - top) / height - .5;
    renderer.setPointerTilt(x / .75, y / .75, !!down || (Math.abs(x) < .6 && Math.abs(y) < .6));
  }
  function release() {
    down = null;
    renderer.setPointerTilt(0, 0, false);
  }
  function flip() {
    const flipped = canvas.getAttribute('aria-pressed') !== 'true';
    renderer.setParams({ flipped });
    canvas.setAttribute('aria-pressed', String(flipped));
  }
  canvas.onpointerdown = event => {
    if (!event.isPrimary || event.button !== 0) return;
    const { left, top, width, height } = renderer.getCardScreenRect();
    if (event.clientX < left || event.clientX > left + width ||
        event.clientY < top || event.clientY > top + height) return;
    canvas.setPointerCapture(event.pointerId);
    down = event;
    tilt(event);
  };
  canvas.onpointermove = tilt;
  canvas.onpointerup = event => {
    if (down?.pointerId !== event.pointerId) return;
    if (Math.hypot(event.clientX - down.clientX, event.clientY - down.clientY) < 8 &&
        event.timeStamp - down.timeStamp < 350) flip();
    release();
  };
  canvas.onpointercancel = canvas.onpointerleave = release;
  window.addEventListener('keydown', event => {
    if (dialog.open || event.repeat || event.metaKey || event.ctrlKey || event.altKey) return;
    if (event.key.toLowerCase() === 'f' ||
        ((event.target === canvas || event.target === document.body) && ['Enter', ' '].includes(event.key))) {
      event.preventDefault();
      flip();
    }
  });
}


async function start() {
  const response = await fetch('./cards/cards.json', {cache: 'no-store'});
  if (!response.ok) throw new Error('Card list unavailable');
  const { cards, defaultCard }: {cards: CardAsset[]; defaultCard: string} = await response.json();
  if (!cards.length) throw new Error('No cards available');
  const url = new URL(location.href);
  const id = url.searchParams.get('card') || defaultCard;
  const card = cards.find(item => item.id === id) || cards[0];
  document.title = card.title;
  canvas.setAttribute('aria-label', 'Flip ' + card.title);
  if (!recording) {
    if (card.videos) enableSharing(card.videos);
    if (cards.length > 1) {
      window.addEventListener('keydown', event => {
        if (dialog.open || event.metaKey || event.altKey || event.ctrlKey) return;
        if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
        const step = event.key === 'ArrowLeft' ? -1 : 1;
        const next = cards[(cards.indexOf(card) + step + cards.length) % cards.length];
        url.searchParams.set('card', next.id);
        location.assign(url);
      });
    }
  }
  await display(card);
}

void start().catch(error => {
  console.error(error);
  document.querySelector('main')!.textContent = 'This card could not be loaded.';
});
