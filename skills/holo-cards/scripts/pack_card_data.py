#!/usr/bin/env python3
"""Optional SAM ViT-B fallback for writing a binary WebGL surface."""

from __future__ import annotations

import argparse
import json
import gzip
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the card surface.")
    parser.add_argument("input", type=Path, help="Input artwork image path")
    parser.add_argument("output", type=Path, help="Output surface.bin path")
    parser.add_argument("--config", type=Path, default=None, help="JSON file defining hero_parts & fg_parts")
    parser.add_argument("--feather", type=float, default=1.1, help="Gaussian feather sigma for SAM masks")
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference")
    parser.add_argument("--depth-floor", type=float, default=0.0, help="If >0, union with depth >= threshold inside hero box")
    args = parser.parse_args()

    if args.output.suffix != ".bin":
        parser.error("The output must be a .bin surface")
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

    rgba = np.empty((*r_ch.shape, 4), dtype=np.uint8)
    for channel, plane in enumerate((r_ch, g_ch, b_ch)):
        rgba[..., channel] = np.round(np.clip(plane, 0, 1) * 255)
    rgba[..., 3] = 255
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(gzip.compress(rgba.tobytes(), compresslevel=6, mtime=0))


if __name__ == "__main__":
    main()
