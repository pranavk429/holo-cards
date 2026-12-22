import { defineConfig } from 'vite';

// Relative base keeps the showcase portable across GitHub Pages project URLs,
// local previews, and any subpath a fork deploys it under.
export default defineConfig({
  base: './',
  server: {
    port: 5173,
    open: false,
  },
  build: {
    target: 'es2022',
    sourcemap: false,
  },
});
