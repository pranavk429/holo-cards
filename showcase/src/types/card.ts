export type ViewMode =
  | 'card'
  | 'packed'
  | 'channel-r'
  | 'channel-g'
  | 'channel-b'
  | 'hole-fill';

export type FrameMode = 'frameless' | 'holo' | 'slab';

export type StudioTheme = 'light' | 'dark';

export interface CardAsset {
  id: string;
  title: string;
  subtitle: string;
  series: string;
  number: string;
  rarity: string;
  artUrl: string;
  dataUrl: string;
  aspect: number;
  /** Normalized UV anchor for the living close-up on the flipped reverse face */
  closeupAnchor: [number, number];
  /** Normalized UV pinpoint glint positions (eye catchlight, jewelry, highlight) */
  glintPoints: [[number, number], [number, number], [number, number]];
  /** RGB tint for drifting atmospheric flecks / petals */
  sparkColor: [number, number, number];
}

export interface CardParams {
  parallax: number;
  foil: number;
  autoTilt: boolean;
  viewMode: ViewMode;
  frameMode: FrameMode;
  theme: StudioTheme;
  flipped: boolean;
}

export const VIEW_MODE_INDEX: Record<ViewMode, number> = {
  card: 0,
  packed: 1,
  'channel-r': 2,
  'channel-g': 3,
  'channel-b': 4,
  'hole-fill': 5,
};

export const FRAME_MODE_INDEX: Record<FrameMode, number> = {
  frameless: 0,
  holo: 1,
  slab: 2,
};
