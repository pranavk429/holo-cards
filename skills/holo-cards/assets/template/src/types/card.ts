export type FrameMode = 'frameless' | 'holo' | 'slab';

export type StudioTheme = 'light' | 'dark';

export interface CardAsset {
  id: string;
  title: string;
  series: string;
  number: string;
  rarity: string;
  artUrl: string;
  surfaceUrl: string;
  videos?: Record<'feed' | 'story' | 'feed-white' | 'story-white', string>;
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
  frameMode: FrameMode;
  theme: StudioTheme;
  flipped: boolean;
}

export const FRAME_MODE_INDEX: Record<FrameMode, number> = {
  frameless: 0,
  holo: 1,
  slab: 2,
};
