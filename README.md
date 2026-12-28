# holo-cards

Turn artwork into interactive holographic cards. Tilt and flip a card, choose an artwork-matched or white background, then share a looping video directly from the viewer.

Works with Claude Code, Antigravity, Codex, Cursor, OpenCode, and any agent supporting the [Agent Skills (`SKILL.md`)](https://agentskills.io/specification) specification.

<p align="center">
  <a href="videos/moonlit-reach.mp4">
    <img src="videos/moonlit-reach.webp" width="380" alt="Moonlit Reach — 3D holographic card loop" />
  </a>
  &nbsp;&nbsp;&nbsp;
  <a href="videos/where-morning-blooms.mp4">
    <img src="videos/where-morning-blooms.webp" width="380" alt="Where Morning Blooms — 3D holographic card loop" />
  </a>
</p>

<p align="center">
  <sub>Click either preview for the full 1080×1350 60 fps H.264 MP4 (<a href="videos/moonlit-reach.mp4">Moonlit Reach</a> · <a href="videos/where-morning-blooms.mp4">Where Morning Blooms</a>).</sub>
</p>

---

## Install

```bash
npx skills add pranavk429/holo-cards
```

Install globally across all projects:

```bash
npx skills add pranavk429/holo-cards -g
```

### Claude Code Plugin Marketplace

```text
/plugin marketplace add pranavk429/holo-cards
/plugin install holo-cards@holo-cards-marketplace
```

### Manual

Copy `skills/holo-cards` into your agent's skills folder:

- **Claude Code:** `~/.claude/skills/holo-cards`
- **Antigravity:** `~/.gemini/antigravity/skills/holo-cards`
- **Project-local:** `.agents/skills/holo-cards`

---

## Usage

Attach one or more images and ask your agent to make holo cards. To run the same workflow yourself, install [uv](https://docs.astral.sh/uv/) and [ffmpeg](https://ffmpeg.org/). Video rendering uses OpenGL 3.3 or later. The first build downloads the ONNX models and caches them locally. Normal use requires no Node.js installation.

```bash
uv run skills/holo-cards/scripts/holo.py build art.png --out ./holo-studio
uv run skills/holo-cards/scripts/holo.py serve --out ./holo-studio --port 5174
```

Open [the local viewer](http://127.0.0.1:5174/). Move the pointer or drag to tilt. Click the card or press F to flip. Use the arrow keys for a batch, or open a card directly with `?card=<slug>`.

The two swatches switch between the artwork background and white. Your preference stays in the browser. **Share** stays visible, even at rest. Choose Feed or Story / Reel and download the MP4 or use your device’s share sheet where supported. Native file sharing requires a compatible browser and a secure context such as HTTPS or localhost.

| Format | Size | Available backgrounds |
| --- | --- | --- |
| Feed | 1080 × 1350 | Artwork, white |
| Story / Reel | 1080 × 1920 | Artwork, white |

Each build prepares four six-second 60 fps H.264 loops per card. Only the selected clip is needed for sharing. Use `--no-video` for an interactive-only build. If ffmpeg or the graphics context is unavailable, the CLI warns and builds the viewer without video controls. Use `doctor` to check your setup.

## Updating an existing installation

Update the skill through your agent’s package manager or replace its installed folder with the latest `skills/holo-cards`. Installed copies and previously built viewers keep their old behavior until updated. To preserve the art and refinements from a v2 studio, import it into an empty folder.

```bash
uv run skills/holo-cards/scripts/holo.py upgrade --source ./old-studio --out ./holo-v3
uv run skills/holo-cards/scripts/holo.py serve --out ./holo-v3
```

## Working with cards

- Use `build` with multiple images to share model loading. Run it again with new filenames to add cards.
- Use [refine](skills/holo-cards/references/prompting-sam-masks.md) for a targeted change. It also regenerates the four videos.
- Use `export --out ./holo-studio --height 1920 --background white --export-dir ./exports` for a separate vertical export.
- Only `dist/` is needed for static hosting. It contains the original artwork, browser assets, a binary rendering surface and the videos. Keep editing caches outside your web root.
- Use `--with-source` to include the editable Vite and TypeScript project. See [renderer notes](skills/holo-cards/references/shader-and-export-notes.md) for development and packaging.

## Rendering

BiRefNet-lite and Depth Anything V2 estimate the subject and distance locally. SlimSAM supports optional refinement. The WebGL 2 viewer uses those estimates to move the artwork in depth, fill newly exposed edges and light the foil. The native video renderer uses the same shader. Original artwork pixels stay intact.

## Credits & License

Shader technique inspired by Justin Finkelman's (`@crtvTeknologist`) open MIT parallax card breakdown ([parallax-cards-jade.vercel.app](https://parallax-cards-jade.vercel.app)).

Released under the [MIT License](./LICENSE).
