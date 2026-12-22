import { CardRenderer } from './gl/cardRenderer';
import './style.css';
import type { CardAsset } from './types/card';
import { mountStudio } from './ui/studio';

interface CardsManifest {
  defaultCard?: string;
  cards: CardAsset[];
}

declare global {
  interface Window {
    __cardRecorder?: {
      ready: Promise<{ width: number; height: number; aspect: number; id: string }>;
      renderLoopFrame: (u: number) => void;
    };
  }
}

async function loadManifest(): Promise<CardsManifest> {
  // Resolve relative to the current page so the showcase works at a project
  // subpath (e.g. GitHub Pages /parallax-cards-skill/) as well as at `/`.
  const manifestUrl = new URL('cards/cards.json', window.location.href);
  const res = await fetch(manifestUrl, { cache: 'no-store' });
  if (!res.ok) {
    throw new Error(`Could not load cards/cards.json (HTTP ${res.status}).`);
  }
  const data = (await res.json()) as CardsManifest;
  if (!Array.isArray(data.cards)) {
    throw new Error('Invalid cards/cards.json: expected a "cards" array.');
  }
  return data;
}

function renderEmptyState(root: HTMLElement, message: string): void {
  const wrap = document.createElement('div');
  wrap.className = 'error-banner';
  const box = document.createElement('div');
  box.className = 'error-card';
  box.textContent = message;
  wrap.appendChild(box);
  root.appendChild(wrap);
}

async function bootstrap(): Promise<void> {
  const app = document.getElementById('app');
  if (!app) {
    throw new Error('Root element #app not found.');
  }

  let manifest: CardsManifest;
  try {
    manifest = await loadManifest();
  } catch (err) {
    renderEmptyState(
      app,
      err instanceof Error ? err.message : 'Failed to load cards/cards.json.',
    );
    return;
  }

  if (manifest.cards.length === 0) {
    renderEmptyState(
      app,
      'No cards configured yet. Add artwork + packed RGB data PNG entries to public/cards/cards.json.',
    );
    return;
  }

  const query = new URLSearchParams(window.location.search);
  if (query.get('record') === '1') {
    document.body.style.background = '#000';
    const cardId = query.get('card') ?? manifest.defaultCard ?? manifest.cards[0].id;
    const asset = manifest.cards.find((c) => c.id === cardId) ?? manifest.cards[0];

    const canvas = document.createElement('canvas');
    canvas.className = 'stage-canvas';
    canvas.style.cursor = 'default';
    app.appendChild(canvas);

    const renderer = new CardRenderer(
      canvas,
      {
        parallax: 1.38,
        foil: 1.12,
        autoTilt: false,
        viewMode: 'card',
        frameMode: 'holo',
        theme: 'dark',
        flipped: false,
      },
      undefined,
      { recordMode: true },
    );

    const ready = renderer.loadCard(asset).then(() => {
      renderer.resize();
      renderer.renderRecordFrame(0);
      return {
        width: canvas.width,
        height: canvas.height,
        aspect: asset.aspect,
        id: asset.id,
      };
    });

    window.__cardRecorder = {
      ready,
      renderLoopFrame: (u: number) => {
        renderer.renderRecordFrame(u);
      },
    };
    return;
  }

  const initialId = query.get('card') ?? manifest.defaultCard ?? manifest.cards[0].id;
  mountStudio(app, manifest.cards, initialId);
}

void bootstrap();
