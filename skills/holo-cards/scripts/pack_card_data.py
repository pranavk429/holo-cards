#!/usr/bin/env python3
"""Pack local SAM subject masks + Depth Anything V2 relative depth into one RGB PNG.

Channel layout (matches the holo card shader contract):
  R = primary hero subject coverage (SAM, 0..255)
  G = secondary / foreground pop-out subject coverage (SAM, 0..255)
  B = normalized relative depth (Depth Anything V2, near=255, far=0)

Original artwork pixels are never modified; the output PNG is pure shader data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage
from transformers import AutoImageProcessor, AutoModelForDepthEstimation, SamModel, SamProcessor

DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
SAM_MODEL_ID = "facebook/sam-vit-base"


def select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def to_px(pt: list[float], width: int, height: int) -> list[float]:
    x, y = float(pt[0]), float(pt[1])
    if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
        return [x * width, y * height]
    return [x, y]


def to_box_px(box: list[float], width: int, height: int) -> list[float]:
    x1, y1, x2, y2 = [float(v) for v in box]
    if all(0.0 <= v <= 1.0 for v in (x1, y1, x2, y2)):
        return [x1 * width, y1 * height, x2 * width, y2 * height]
    return [x1, y1, x2, y2]


def to_device_fp32(inputs: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in inputs.items():
        if torch.is_tensor(v):
            if v.dtype == torch.float64:
                v = v.to(dtype=torch.float32)
            out[k] = v.to(device)
        else:
            out[k] = v
    return out


def load_depth_map(image: Image.Image, device: torch.device) -> np.ndarray:
    try:
        processor = AutoImageProcessor.from_pretrained(DEPTH_MODEL_ID, local_files_only=True)
        model = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL_ID, local_files_only=True)
    except Exception:
        processor = AutoImageProcessor.from_pretrained(DEPTH_MODEL_ID)
        model = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL_ID)

    model.to(device).eval()
    inputs = to_device_fp32(processor(images=image, return_tensors="pt"), device)

    with torch.no_grad():
        predicted = model(**inputs).predicted_depth

    interp = torch.nn.functional.interpolate(
        predicted.unsqueeze(1),
        size=(image.height, image.width),
        mode="bicubic",
        align_corners=False,
    ).squeeze()

    depth = interp.float().cpu().numpy()
    p_low, p_high = np.percentile(depth, [1.5, 99.2])
    if p_high - p_low < 1e-6:
        return np.zeros((image.height, image.width), dtype=np.float32)
    return np.clip((depth - p_low) / (p_high - p_low), 0.0, 1.0).astype(np.float32)


def run_sam_part(
    processor: SamProcessor,
    model: SamModel,
    image: Image.Image,
    device: torch.device,
    part: dict[str, Any],
    image_embeddings: torch.Tensor | None = None,
) -> tuple[np.ndarray, float]:
    w, h = image.size
    kwargs: dict[str, Any] = {"return_tensors": "pt"}

    if part.get("pos"):
        pos = [to_px(p, w, h) for p in part["pos"]]
        neg = [to_px(p, w, h) for p in part.get("neg", [])]
        kwargs["input_points"] = [[pos + neg]]
        kwargs["input_labels"] = [[[1] * len(pos) + [0] * len(neg)]]

    if part.get("box"):
        box = to_box_px(part["box"], w, h)
        kwargs["input_boxes"] = [[box]]

    inputs = to_device_fp32(processor(image, **kwargs), device)

    with torch.no_grad():
        if image_embeddings is not None:
            inputs.pop("pixel_values", None)
            outputs = model(image_embeddings=image_embeddings, **inputs)
        else:
            outputs = model(**inputs)

    masks = processor.image_processor.post_process_masks(
        outputs.pred_masks.cpu(),
        inputs["original_sizes"].cpu(),
        inputs["reshaped_input_sizes"].cpu(),
    )[0][0].numpy()
    scores = outputs.iou_scores.cpu().numpy()[0, 0]

    mask_idx = part.get("mask_idx")
    if mask_idx is None:
        best = int(np.argmax(scores))
    else:
        best = int(np.clip(int(mask_idx), 0, len(masks) - 1))

    return masks[best].astype(np.float32), float(scores[best])


def clean_mask(mask: np.ndarray, close_iters: int = 2, fill_holes: bool = True) -> np.ndarray:
    b = mask > 0.5
    if close_iters > 0:
        b = ndimage.binary_closing(b, iterations=close_iters)
    if fill_holes:
        b = ndimage.binary_fill_holes(b)
    return b.astype(np.float32)


def feather_mask(mask: np.ndarray, sigma: float = 1.1) -> np.ndarray:
    if sigma <= 0:
        return np.clip(mask, 0.0, 1.0).astype(np.float32)
    return np.clip(ndimage.gaussian_filter(mask.astype(np.float32), sigma=sigma), 0.0, 1.0)


def save_debug_sheet(
    image: Image.Image,
    r_ch: np.ndarray,
    g_ch: np.ndarray,
    b_ch: np.ndarray,
    packed: np.ndarray,
    out_path: Path,
    hero_parts: list[dict[str, Any]],
    fg_parts: list[dict[str, Any]],
) -> None:
    w, h = image.size
    pad = 12
    label_h = 28
    canvas = Image.new("RGB", (w * 5 + pad * 6, h + pad * 2 + label_h), (18, 17, 22))
    draw = ImageDraw.Draw(canvas)

    def gray_rgb(arr: np.ndarray, tint: tuple[float, float, float]) -> Image.Image:
        u8 = np.clip(arr, 0.0, 1.0)
        rgb = np.stack([u8 * tint[0], u8 * tint[1], u8 * tint[2]], axis=-1)
        return Image.fromarray((rgb * 255).astype(np.uint8), mode="RGB")

    marked = image.copy()
    md = ImageDraw.Draw(marked)
    for part in hero_parts:
        if part.get("box"):
            md.rectangle(to_box_px(part["box"], w, h), outline=(255, 70, 130), width=2)
        for p in part.get("pos", []):
            x, y = to_px(p, w, h)
            md.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(255, 70, 130), outline=(255, 255, 255))
        for p in part.get("neg", []):
            x, y = to_px(p, w, h)
            md.rectangle((x - 3, y - 3, x + 3, y + 3), fill=(30, 30, 35), outline=(255, 255, 255))
    for part in fg_parts:
        if part.get("box"):
            md.rectangle(to_box_px(part["box"], w, h), outline=(60, 255, 130), width=2)
        for p in part.get("pos", []):
            x, y = to_px(p, w, h)
            md.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(60, 255, 130), outline=(0, 0, 0))

    panels = [
        ("Art + SAM prompts", marked),
        ("R: Hero (SAM)", gray_rgb(r_ch, (1.0, 0.35, 0.48))),
        ("G: Foreground (SAM)", gray_rgb(g_ch, (0.30, 1.0, 0.56))),
        ("B: Depth (DAv2)", gray_rgb(b_ch, (0.45, 0.65, 1.0))),
        ("Packed RGB PNG", Image.fromarray(packed, mode="RGB")),
    ]

    for idx, (label, panel) in enumerate(panels):
        x0 = pad + idx * (w + pad)
        draw.text((x0, pad), label, fill=(235, 232, 240))
        canvas.paste(panel, (x0, pad + label_h))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack SAM + Depth Anything V2 into RGB data PNG.")
    parser.add_argument("input", type=Path, help="Input artwork image path")
    parser.add_argument("output", type=Path, help="Output packed RGB PNG path")
    parser.add_argument("--config", type=Path, default=None, help="JSON file defining hero_parts & fg_parts")
    parser.add_argument("--debug", type=Path, default=None, help="Optional side-by-side debug sheet PNG")
    parser.add_argument("--feather", type=float, default=1.1, help="Gaussian feather sigma for SAM masks")
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference")
    parser.add_argument("--depth-floor", type=float, default=0.0, help="If >0, union with depth >= threshold inside hero box")
    args = parser.parse_args()

    device = torch.device("cpu") if args.cpu else select_device()
    print(f"Using device: {device}")

    image = Image.open(args.input).convert("RGB")
    w, h = image.size
    print(f"Loaded {args.input} ({w}x{h})")

    print(f"Running {DEPTH_MODEL_ID}...")
    depth = load_depth_map(image, device)

    print(f"Running {SAM_MODEL_ID}...")
    try:
        sam_proc = SamProcessor.from_pretrained(SAM_MODEL_ID, local_files_only=True)
        sam_model = SamModel.from_pretrained(SAM_MODEL_ID, local_files_only=True)
    except Exception:
        sam_proc = SamProcessor.from_pretrained(SAM_MODEL_ID)
        sam_model = SamModel.from_pretrained(SAM_MODEL_ID)
    sam_model.to(device).eval()

    hero_parts: list[dict[str, Any]] = []
    fg_parts: list[dict[str, Any]] = []
    depth_hero_thresh: float | None = args.depth_floor if args.depth_floor > 0 else None

    if args.config is not None:
        cfg = json.loads(args.config.read_text())
        hero_parts = cfg.get("hero_parts", [])
        fg_parts = cfg.get("fg_parts", [])
        if cfg.get("depth_hero_threshold") is not None:
            depth_hero_thresh = float(cfg["depth_hero_threshold"])
    else:
        hi = depth >= np.percentile(depth, 55)
        ys, xs = np.where(hi)
        cx, cy = float(np.median(xs)), float(np.median(ys))
        hero_parts = [{"pos": [[cx / w, cy / h]], "neg": [[0.04, 0.04], [0.96, 0.04]], "mask_idx": 2}]

    # Encode the image ONCE (~95% of SAM compute) and reuse embeddings across all hero & fg parts
    image_embeddings: torch.Tensor | None = None
    if hero_parts or fg_parts:
        base_inputs = to_device_fp32(sam_proc(image, return_tensors="pt"), device)
        with torch.no_grad():
            image_embeddings = sam_model.get_image_embeddings(base_inputs["pixel_values"])

    hero_union = np.zeros((h, w), dtype=np.float32)
    for i, part in enumerate(hero_parts):
        m, score = run_sam_part(sam_proc, sam_model, image, device, part, image_embeddings=image_embeddings)
        print(f"Hero part {i}: cov={m.mean():.3f}, score={score:.3f}")
        hero_union = np.maximum(hero_union, m)

    if depth_hero_thresh is not None:
        d_mask = (depth >= depth_hero_thresh).astype(np.float32)
        print(f"Depth-assisted hero thresh={depth_hero_thresh:.2f}: cov={d_mask.mean():.3f}")
        hero_union = np.maximum(hero_union, d_mask)

    fg_union = np.zeros((h, w), dtype=np.float32)
    for i, part in enumerate(fg_parts):
        m, score = run_sam_part(sam_proc, sam_model, image, device, part, image_embeddings=image_embeddings)
        print(f"FG part {i}: cov={m.mean():.3f}, score={score:.3f}")
        fg_union = np.maximum(fg_union, m)

    hero_clean = clean_mask(hero_union, close_iters=2, fill_holes=True)
    fg_clean = clean_mask(fg_union, close_iters=1, fill_holes=True)

    r_ch = feather_mask(hero_clean, sigma=args.feather)
    g_ch = feather_mask(fg_clean, sigma=max(0.9, args.feather * 0.85))
    b_ch = ndimage.gaussian_filter(depth, sigma=0.5)

    print(f"Final coverage -> R(hero)={r_ch.mean():.3f}, G(fg)={g_ch.mean():.3f}, B(depth_mean)={b_ch.mean():.3f}")

    packed = np.stack(
        [
            np.round(np.clip(r_ch, 0.0, 1.0) * 255.0).astype(np.uint8),
            np.round(np.clip(g_ch, 0.0, 1.0) * 255.0).astype(np.uint8),
            np.round(np.clip(b_ch, 0.0, 1.0) * 255.0).astype(np.uint8),
        ],
        axis=-1,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(packed, mode="RGB").save(args.output, format="PNG")
    print(f"Saved packed RGB data PNG -> {args.output}")

    if args.debug is not None:
        save_debug_sheet(image, r_ch, g_ch, b_ch, packed, args.debug, hero_parts, fg_parts)
        print(f"Saved debug sheet -> {args.debug}")


if __name__ == "__main__":
    main()
