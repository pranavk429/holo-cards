#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "onnxruntime>=1.19",
#   "huggingface-hub>=0.25",
#   "numpy>=1.26",
#   "pillow>=10.0",
#   "scipy>=1.13",
#   "moderngl>=5.11",
# ]
# ///
"""Build and serve a card-only WebGL viewer with Feed and Story loop downloads."""

from __future__ import annotations

import argparse
import colorsys
import functools
import gc
import http.server
import json
import math
import os
import platform
import re
import shutil
import gzip
import tempfile
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from PIL import Image
from scipy import ndimage

# Silence noisy ORT C++ constant-folding warnings so stdout remains clean JSON.
ort.set_default_logger_severity(3)

SKILL_DIR = Path(__file__).resolve().parent.parent
DIST_TEMPLATE_DIR = SKILL_DIR / "assets" / "dist"
SOURCE_TEMPLATE_DIR = SKILL_DIR / "assets" / "template"

DEPTH_REPO = "onnx-community/depth-anything-v2-small"
DEPTH_FILE_HIGH = "onnx/model_fp16.onnx"
DEPTH_FILE_FAST = "onnx/model_int8.onnx"

MATTE_REPO_HIGH = "onnx-community/BiRefNet_lite-ONNX"
MATTE_FILE_HIGH = "onnx/model_fp16.onnx"

MATTE_REPO_FAST = "briaai/RMBG-1.4"
MATTE_FILE_FAST = "onnx/model_quantized.onnx"

SAM_REPO = "Xenova/slimsam-77-uniform"
SAM_ENC_FILE = "onnx/vision_encoder_fp16.onnx"
SAM_DEC_FILE = "onnx/prompt_encoder_mask_decoder_fp16.onnx"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

SAM_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32).reshape(1, 3, 1, 1)
SAM_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32).reshape(1, 3, 1, 1)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", name.strip().lower()).strip("-")
    return s or "card"


def titleize(slug: str) -> str:
    return " ".join(w.capitalize() for w in slug.split("-") if w) or "Untitled Card"


def even(n: float) -> int:
    v = int(round(n))
    return v if v % 2 == 0 else v + 1


def download_cached(repo_id: str, filename: str) -> str:
    try:
        return hf_hub_download(repo_id=repo_id, filename=filename, local_files_only=True)
    except Exception:
        return hf_hub_download(repo_id=repo_id, filename=filename)


def make_ort_session(model_path: str, allow_coreml: bool = True, low_mem: bool = False) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # On Apple Silicon, staying within P-core count (4) avoids E-core barrier stalls and cuts memory arenas.
    default_threads = 4 if (platform.system() == "Darwin" and platform.machine() == "arm64") else max(1, min(8, os.cpu_count() or 4))
    opts.intra_op_num_threads = default_threads
    opts.enable_mem_pattern = True
    opts.enable_cpu_mem_arena = not low_mem
    avail = ort.get_available_providers()
    providers: list[Any] = []
    if "CUDAExecutionProvider" in avail:
        providers.append("CUDAExecutionProvider")
    elif "DmlExecutionProvider" in avail:
        providers.append("DmlExecutionProvider")
    elif allow_coreml and "CoreMLExecutionProvider" in avail:
        providers.append(
            (
                "CoreMLExecutionProvider",
                {
                    "MLComputeUnits": "ALL",
                    "ModelFormat": "MLProgram",
                },
            )
        )
    providers.append("CPUExecutionProvider")
    try:
        return ort.InferenceSession(model_path, sess_options=opts, providers=providers)
    except Exception:
        return ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])


def resize_float_map(arr: np.ndarray, width: int, height: int) -> np.ndarray:
    img = Image.fromarray(arr.astype(np.float32), mode="F")
    resized = img.resize((width, height), resample=Image.Resampling.BICUBIC)
    return np.asarray(resized, dtype=np.float32)


def fast_guided_filter(guide: np.ndarray, src: np.ndarray, radius: int = 8, eps: float = 1e-3) -> np.ndarray:
    """Fast edge-preserving O(N) box guided filter in pure numpy/scipy."""
    size = 2 * radius + 1
    mean_i = ndimage.uniform_filter(guide, size=size, mode="nearest")
    mean_p = ndimage.uniform_filter(src, size=size, mode="nearest")
    mean_ip = ndimage.uniform_filter(guide * src, size=size, mode="nearest")
    cov_ip = mean_ip - mean_i * mean_p
    mean_ii = ndimage.uniform_filter(guide * guide, size=size, mode="nearest")
    var_i = mean_ii - mean_i * mean_i
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    mean_a = ndimage.uniform_filter(a, size=size, mode="nearest")
    mean_b = ndimage.uniform_filter(b, size=size, mode="nearest")
    return np.clip(mean_a * guide + mean_b, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# ONNX Model Runners (Loaded Once Per Process)
# ---------------------------------------------------------------------------

class ModelHub:
    def __init__(self, use_cpu: bool = False, fast: bool = False) -> None:
        self.use_cpu = use_cpu
        self.fast = fast
        self._depth: ort.InferenceSession | None = None
        self._matte: ort.InferenceSession | None = None
        self._sam_enc: ort.InferenceSession | None = None
        self._sam_dec: ort.InferenceSession | None = None

    @property
    def depth(self) -> ort.InferenceSession:
        if self._depth is None:
            fname = DEPTH_FILE_FAST if self.fast else DEPTH_FILE_HIGH
            p = download_cached(DEPTH_REPO, fname)
            # Measured on Apple Silicon: CPU NEON is 4.7x faster and ~1 GB leaner than CoreML MLProgram for DAv2.
            self._depth = make_ort_session(p, allow_coreml=False)
        return self._depth

    @property
    def matte(self) -> ort.InferenceSession:
        if self._matte is None:
            repo = MATTE_REPO_FAST if self.fast else MATTE_REPO_HIGH
            fname = MATTE_FILE_FAST if self.fast else MATTE_FILE_HIGH
            p = download_cached(repo, fname)
            self._matte = make_ort_session(p, allow_coreml=False, low_mem=not self.fast)
        return self._matte

    @property
    def sam_enc(self) -> ort.InferenceSession:
        if self._sam_enc is None:
            p = download_cached(SAM_REPO, SAM_ENC_FILE)
            # Measured on Apple Silicon: CoreML is 2.5x faster than CPU for SlimSAM's static 1024x1024 encoder.
            self._sam_enc = make_ort_session(p, allow_coreml=not self.use_cpu)
        return self._sam_enc

    @property
    def sam_dec(self) -> ort.InferenceSession:
        if self._sam_dec is None:
            p = download_cached(SAM_REPO, SAM_DEC_FILE)
            self._sam_dec = make_ort_session(p, allow_coreml=False)
        return self._sam_dec

    def release_depth(self) -> None:
        self._depth = None
        gc.collect()

    def release_matte(self) -> None:
        self._matte = None
        gc.collect()


def predict_depth(hub: ModelHub, image: Image.Image) -> np.ndarray:
    """Exact Depth-Anything-V2-Small relative depth normalized to [0..1] (near=1, far=0)."""
    w, h = image.size
    # Match HF DepthAnythingV2 preprocessing: shortest edge = 518, dimensions multiples of 14.
    scale = 518.0 / min(w, h)
    nw = max(14, int(round((w * scale) / 14.0)) * 14)
    nh = max(14, int(round((h * scale) / 14.0)) * 14)
    # Cap max dimension so ultra-panoramic art stays light.
    if max(nw, nh) > 784:
        cap = 784.0 / max(nw, nh)
        nw = max(14, int(round((nw * cap) / 14.0)) * 14)
        nh = max(14, int(round((nh * cap) / 14.0)) * 14)

    resized = image.resize((nw, nh), resample=Image.Resampling.BICUBIC)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = np.transpose(arr, (2, 0, 1))[None, ...]
    tensor = (tensor - IMAGENET_MEAN) / IMAGENET_STD

    out = hub.depth.run(None, {"pixel_values": tensor.astype(np.float32)})[0]
    pred = np.squeeze(out).astype(np.float32)
    full = resize_float_map(pred, w, h)

    p_low, p_high = np.percentile(full, [1.5, 99.2])
    if p_high - p_low < 1e-6:
        return np.zeros((h, w), dtype=np.float32)
    return np.clip((full - p_low) / (p_high - p_low), 0.0, 1.0).astype(np.float32)


def predict_matte(hub: ModelHub, image: Image.Image) -> np.ndarray:
    """Zero-prompt dichotomous foreground alpha matte [0..1] (BiRefNet-lite default, RMBG-1.4 in --fast)."""
    w, h = image.size
    resized = image.resize((1024, 1024), resample=Image.Resampling.LANCZOS)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    if hub.fast:
        tensor = np.transpose(arr - 0.5, (2, 0, 1))[None, ...]
        in_name = hub.matte.get_inputs()[0].name
        out = hub.matte.run(None, {in_name: tensor.astype(np.float32)})[0]
    else:
        tensor = np.transpose(arr, (2, 0, 1))[None, ...]
        tensor = (tensor - IMAGENET_MEAN) / IMAGENET_STD
        out = hub.matte.run(None, {"input_image": tensor.astype(np.float32)})[0]
    raw = np.squeeze(out).astype(np.float32)
    if float(raw.min()) < -0.05 or float(raw.max()) > 1.05:
        raw = 1.0 / (1.0 + np.exp(-np.clip(raw, -30.0, 30.0)))
    raw = np.clip(raw, 0.0, 1.0)
    return np.clip(resize_float_map(raw, w, h), 0.0, 1.0).astype(np.float32)


def compute_sam_embeddings(hub: ModelHub, image: Image.Image) -> dict[str, np.ndarray]:
    """Run SlimSAM vision encoder ONCE and cache embeddings for instant sub-10ms refinements."""
    w, h = image.size
    scale = 1024.0 / max(w, h)
    rw = max(1, int(round(w * scale)))
    rh = max(1, int(round(h * scale)))
    resized = image.resize((rw, rh), resample=Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)  # [rh, rw, 3] in 0..255
    chw = np.transpose(arr, (2, 0, 1))[None, ...]
    norm = (chw - SAM_MEAN) / SAM_STD
    padded = np.zeros((1, 3, 1024, 1024), dtype=np.float32)
    padded[:, :, :rh, :rw] = norm

    emb, pos_emb = hub.sam_enc.run(None, {"pixel_values": padded})
    return {
        "image_embeddings": emb.astype(np.float32),
        "image_positional_embeddings": pos_emb.astype(np.float32),
        "meta": np.array([w, h, rw, rh], dtype=np.int32),
    }


def run_slimsam_prompt(
    hub: ModelHub,
    sam_cache: dict[str, np.ndarray],
    box: list[float] | None = None,
    pos: list[list[float]] | None = None,
    neg: list[list[float]] | None = None,
    mask_idx: int | None = None,
) -> tuple[np.ndarray, float]:
    """Decode one box/point prompt from cached SlimSAM embeddings (~8 ms).

    Xenova/slimsam-77-uniform exports only point prompts (labels 1=pos, 0=neg) and
    returns masks largest-first. We translate box prompts into positive center points
    + an 8-point outer negative ring, sort masks smallest->largest for V1 parity, and
    pick the highest box-IoU mask (gated cleanly to a slightly padded box).
    """
    w, h, rw, rh = [int(x) for x in sam_cache["meta"]]
    sx = rw / float(w)
    sy = rh / float(h)

    pts: list[list[float]] = []
    labels: list[int] = []

    def norm_to_1024(p: list[float]) -> list[float]:
        x, y = float(p[0]), float(p[1])
        if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
            return [x * w * sx, y * h * sy]
        return [x * sx, y * sy]

    box_norm: tuple[float, float, float, float] | None = None
    if box:
        x1, y1, x2, y2 = [float(v) for v in box]
        if not all(0.0 <= v <= 1.0 for v in (x1, y1, x2, y2)):
            x1, y1, x2, y2 = x1 / w, y1 / h, x2 / w, y2 / h
        x1, x2 = min(x1, x2), max(x1, x2)
        y1, y2 = min(y1, y2), max(y1, y2)
        box_norm = (x1, y1, x2, y2)

    if pos:
        for p in pos:
            pts.append(norm_to_1024(p))
            labels.append(1)
    elif box_norm is not None:
        x1, y1, x2, y2 = box_norm
        pts.append(norm_to_1024([0.5 * (x1 + x2), 0.5 * (y1 + y2)]))
        labels.append(1)

    if neg:
        for p in neg:
            pts.append(norm_to_1024(p))
            labels.append(0)

    if box_norm is not None:
        x1, y1, x2, y2 = box_norm
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        pad_x = max(0.015, (x2 - x1) * 0.06)
        pad_y = max(0.015, (y2 - y1) * 0.06)
        for nx, ny in (
            (x1 - pad_x, y1 - pad_y),
            (cx, y1 - pad_y),
            (x2 + pad_x, y1 - pad_y),
            (x1 - pad_x, cy),
            (x2 + pad_x, cy),
            (x1 - pad_x, y2 + pad_y),
            (cx, y2 + pad_y),
            (x2 + pad_x, y2 + pad_y),
        ):
            if 0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0:
                pts.append(norm_to_1024([nx, ny]))
                labels.append(0)

    if not pts:
        return np.zeros((h, w), dtype=np.float32), 0.0

    in_pts = np.array([[pts]], dtype=np.float32)  # [1, 1, N, 2]
    in_lbl = np.array([[labels]], dtype=np.int64)  # [1, 1, N]

    iou_scores, pred_masks = hub.sam_dec.run(
        None,
        {
            "input_points": in_pts,
            "input_labels": in_lbl,
            "image_embeddings": sam_cache["image_embeddings"],
            "image_positional_embeddings": sam_cache["image_positional_embeddings"],
        },
    )

    scores = iou_scores[0, 0]
    raw_masks = pred_masks[0, 0]  # [3, 256, 256]
    crop_w = max(1, int(round(rw * (256.0 / 1024.0))))
    crop_h = max(1, int(round(rh * (256.0 / 1024.0))))

    decoded: list[tuple[np.ndarray, float, float]] = []
    for i in range(len(raw_masks)):
        cropped = raw_masks[i][:crop_h, :crop_w]
        full_logits = resize_float_map(cropped, w, h)
        prob = 1.0 / (1.0 + np.exp(-np.clip(full_logits, -20.0, 20.0)))
        mb = (prob > 0.5).astype(np.float32)
        decoded.append((mb, float(scores[i]), float(mb.mean())))

    # Sort ascending by area so mask_idx=0 is tightest, 1 is medium, 2 is whole object (V1 parity).
    decoded.sort(key=lambda item: item[2])

    if mask_idx is not None:
        chosen_m, chosen_sc, _ = decoded[int(np.clip(mask_idx, 0, len(decoded) - 1))]
    elif box_norm is not None:
        x1, y1, x2, y2 = box_norm
        bx1, by1 = max(0, int(round(x1 * w))), max(0, int(round(y1 * h)))
        bx2, by2 = min(w, int(round(x2 * w))), min(h, int(round(y2 * h)))
        box_mask = np.zeros((h, w), dtype=bool)
        box_mask[by1:by2, bx1:bx2] = True
        best_iou = -1.0
        chosen_m, chosen_sc = decoded[-1][0], decoded[-1][1]
        for mb, sc, _ in decoded:
            b = mb > 0.5
            inter = float((b & box_mask).sum())
            union = float((b | box_mask).sum())
            iou = inter / max(1.0, union)
            if iou > best_iou:
                best_iou = iou
                chosen_m, chosen_sc = mb, sc
    else:
        chosen_m, chosen_sc, _ = max(decoded, key=lambda item: item[1])

    if box_norm is not None:
        x1, y1, x2, y2 = box_norm
        pad_x = max(0.02, (x2 - x1) * 0.08)
        pad_y = max(0.02, (y2 - y1) * 0.08)
        gx1, gy1 = max(0, int(round((x1 - pad_x) * w))), max(0, int(round((y1 - pad_y) * h)))
        gx2, gy2 = min(w, int(round((x2 + pad_x) * w))), min(h, int(round((y2 + pad_y) * h)))
        gate = np.zeros((h, w), dtype=np.float32)
        gate[gy1:gy2, gx1:gx2] = 1.0
        chosen_m = chosen_m * gate

    return chosen_m, chosen_sc


# ---------------------------------------------------------------------------
# Automatic Saliency x Depth 3-Plane Fusion + Metadata + QA
# ---------------------------------------------------------------------------

def fuse_planes(
    image: Image.Image,
    matte: np.ndarray,
    depth: np.ndarray,
    feather: float | None = None,
    keep_all_salient: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Fuse continuous BiRefNet matte + Depth Anything V2 into crisp R (hero), G (fg), B (depth)."""
    h, w = depth.shape
    rgb = np.asarray(image, dtype=np.float32) / 255.0
    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]

    # 1. Clean Hero mask (R): preserve BiRefNet's fine hair-strand edges while healing any interior pinholes.
    core = matte > 0.45
    core_closed = ndimage.binary_closing(core, iterations=1)
    core_filled = ndimage.binary_fill_holes(core_closed)
    # Only fill interior holes smaller than 3.5% of image area so real background gaps (between arms/legs) stay open!
    holes = core_filled & (~core_closed)
    labeled_holes, n_holes = ndimage.label(holes)
    hole_fill = np.zeros_like(core)
    max_hole_px = int(w * h * 0.035)
    if n_holes > 0:
        sizes = ndimage.sum(holes, labeled_holes, range(1, n_holes + 1))
        for idx, sz in enumerate(sizes, start=1):
            if sz <= max_hole_px:
                hole_fill |= labeled_holes == idx

    hero = np.maximum(matte, hole_fill.astype(np.float32))

    # Guard against dual-portrait artworks where a giant background statue/portrait got grabbed by BiRefNet:
    # drop disconnected salient components that sit dramatically deeper in Z than the primary subject.
    if not keep_all_salient:
        comp_bin = hero > 0.35
        labeled, n_comp = ndimage.label(comp_bin)
        if n_comp > 1:
            comp_info: list[tuple[int, int, float]] = []
            for idx in range(1, n_comp + 1):
                m = labeled == idx
                area = int(m.sum())
                if area < int(w * h * 0.002):
                    continue
                med_d = float(np.median(depth[m]))
                comp_info.append((idx, area, med_d))
            if comp_info:
                # Primary subject = largest component weighted by closeness
                primary = max(comp_info, key=lambda t: t[1] * (0.4 + t[2]))
                prim_d = primary[2]
                for idx, area, med_d in comp_info:
                    if idx != primary[0] and med_d < prim_d - 0.30 and area > int(w * h * 0.04):
                        hero[labeled == idx] *= 0.0

    # Fallback if BiRefNet found almost nothing (e.g., full-bleed abstract scene): use upper depth ramp.
    fallback_used = False
    if float((hero > 0.5).mean()) < 0.04:
        fallback_used = True
        thresh = float(np.percentile(depth, 58))
        hero = fast_guided_filter(luma, (depth >= thresh).astype(np.float32), radius=8, eps=1e-3)

    # 2. Automatic Foreground Pop-Out mask (G):
    # Extract distinct high-depth elements standing clearly closer than the hero's median body plane.
    hero_bin = hero > 0.45
    fg = np.zeros((h, w), dtype=np.float32)

    if hero_bin.sum() > 200:
        hero_depths = depth[hero_bin]
        d_med = float(np.median(hero_depths))
        d_p76 = float(np.percentile(hero_depths, 76))
        d_p96 = float(np.percentile(hero_depths, 96))

        # Only promote foreground pop-outs when there is real depth relief ahead of the hero body
        if (d_p96 - d_med) >= 0.13:
            fg_thresh = max(d_med + 0.11, d_p76, 0.70)
            # Allow both close hero appendages/props AND detached close foreground objects (bubbles, flowers, birds)
            near_cand = (depth >= fg_thresh) & ((hero > 0.20) | (depth >= max(0.84, d_p96 - 0.03)))
            near_cand = ndimage.binary_opening(near_cand, iterations=1)
            near_cand = ndimage.binary_closing(near_cand, iterations=2)
            near_cand = ndimage.binary_fill_holes(near_cand)

            lab_fg, n_fg = ndimage.label(near_cand)
            min_fg_px = max(64, int(w * h * 0.0018))
            max_detached_px = int(w * h * 0.24)
            fg_kept = np.zeros((h, w), dtype=bool)
            for idx in range(1, n_fg + 1):
                comp = lab_fg == idx
                area = int(comp.sum())
                if area < min_fg_px or area > max_detached_px:
                    continue

                # Detachment Invariant: auto-G only promotes genuinely detached foreground
                # objects (floating orbs, petals, bubbles, shards, corner crystals). Never
                # slice an attached body part (dress, limbs, shoes, face) off R — continuous
                # Depth Anything V2 bas-relief on R handles body depth smoothly with zero tearing.
                # For held/overlapping props (flowers, weapons, boxes), use `refine --fg-box`.
                perim = ndimage.binary_dilation(comp, iterations=2) & (~comp)
                perim_hero = perim & hero_bin
                seam_ratio = float(perim_hero.sum()) / max(1.0, float(perim.sum()))
                if seam_ratio >= 0.22:
                    continue

                fg_kept |= comp

            if fg_kept.any():
                # Snap foreground edges sharply to artwork edges via guided filter
                fg = fast_guided_filter(luma, fg_kept.astype(np.float32), radius=max(4, w // 140), eps=1.5e-3)
                fg = np.clip((fg - 0.15) / 0.72, 0.0, 1.0)

    # Subtle edge feathering scaled to resolution (keeps BiRefNet hair sharpness!)
    if feather is None:
        sigma_r = 0.65 if w < 600 else 0.95
        sigma_g = 0.90 if w < 600 else 1.25
    else:
        sigma_r = max(0.0, feather * 0.6)
        sigma_g = max(0.0, feather * 0.85)

    r_ch = np.clip(ndimage.gaussian_filter(hero, sigma=sigma_r), 0.0, 1.0) if sigma_r > 0 else np.clip(hero, 0.0, 1.0)
    g_ch = np.clip(ndimage.gaussian_filter(fg, sigma=sigma_g), 0.0, 1.0) if sigma_g > 0 else np.clip(fg, 0.0, 1.0)
    b_ch = np.clip(ndimage.gaussian_filter(depth, sigma=0.5), 0.0, 1.0)

    # Keep coverage checks internal. Only the overall result goes into the build report.
    hero_cov = float(r_ch.mean())
    depth_std = float(b_ch.std())
    warnings: list[str] = []
    if fallback_used:
        warnings.append("Salient matte coverage was very low; used depth fallback. Consider refine --hero-add-box.")
    if hero_cov < 0.08:
        warnings.append(f"Hero coverage unusually small ({hero_cov:.2f}).")
    elif hero_cov > 0.88:
        warnings.append(f"Hero coverage very high ({hero_cov:.2f}); check for background bleed.")
    if depth_std < 0.10:
        warnings.append(f"Low depth contrast (std={depth_std:.2f}).")

    qa = {
        "status": "NEEDS_REFINE" if warnings else "PASS",
        "hero_coverage": round(hero_cov, 4),
        "depth_std": round(depth_std, 4),
        "warnings": warnings,
    }
    return r_ch.astype(np.float32), g_ch.astype(np.float32), b_ch.astype(np.float32), qa


def extract_card_metadata(
    image: Image.Image,
    r_ch: np.ndarray,
    b_ch: np.ndarray,
) -> dict[str, Any]:
    """Automatically compute aspect, closeupAnchor, 3 glintPoints, and luminous sparkColor."""
    w, h = image.size
    rgb = np.asarray(image, dtype=np.float32) / 255.0
    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]

    # 1. closeupAnchor: focal center in upper 14%..46% of the hero bounding box weighted by depth
    hero_bin = r_ch > 0.45
    if hero_bin.sum() > 100:
        ys, xs = np.where(hero_bin)
        y1, y2 = int(ys.min()), int(ys.max())
        x1, x2 = int(xs.min()), int(xs.max())
        fy1 = y1 + int(0.10 * (y2 - y1))
        fy2 = y1 + int(0.42 * (y2 - y1))
        band = np.zeros_like(hero_bin)
        band[fy1:max(fy1 + 1, fy2), x1:max(x1 + 1, x2)] = True
        weights = (band & hero_bin).astype(np.float32) * (0.35 + b_ch) * r_ch
        if float(weights.sum()) > 1e-3:
            yy, xx = np.indices((h, w), dtype=np.float32)
            cx = float((xx * weights).sum() / weights.sum()) / w
            cy = float((yy * weights).sum() / weights.sum()) / h
        else:
            cx, cy = 0.5, 0.34
    else:
        cx, cy = 0.5, 0.34
    closeup_anchor = [round(float(np.clip(cx, 0.24, 0.76)), 3), round(float(np.clip(cy, 0.22, 0.74)), 3)]

    # 2. glintPoints: 3 well-separated local specular highlight peaks inside hero
    blur = ndimage.gaussian_filter(luma, sigma=max(3.0, w / 110.0))
    spec_score = np.maximum(0.0, luma - blur) * (0.4 + 0.6 * luma) * (r_ch > 0.45)
    # Downsample to grid for fast non-maximum suppression
    gh, gw = min(160, h), min(160, w)
    small = resize_float_map(spec_score, gw, gh)
    flat_idx = np.argsort(small.ravel())[::-1]
    glints: list[list[float]] = []
    for idx in flat_idx[:2000]:
        py, px = divmod(int(idx), gw)
        nx = (px + 0.5) / gw
        ny = (py + 0.5) / gh
        if not (0.08 <= nx <= 0.92 and 0.08 <= ny <= 0.92):
            continue
        if all(math.hypot(nx - gx, ny - gy) >= 0.14 for gx, gy in glints):
            glints.append([round(nx, 3), round(ny, 3)])
            if len(glints) == 3:
                break
    defaults = [[closeup_anchor[0], max(0.15, closeup_anchor[1] - 0.04)], [0.50, 0.52], [0.64, 0.38]]
    while len(glints) < 3:
        glints.append([round(defaults[len(glints)][0], 3), round(defaults[len(glints)][1], 3)])

    # 3. sparkColor: vibrant accent color from artwork HSV distribution
    small_rgb = np.asarray(image.resize((96, 96), resample=Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    pixels = small_rgb.reshape(-1, 3)
    best_hue = 0.56
    hue_bins = np.zeros(36, dtype=np.float32)
    for r, g, b in pixels:
        hh, ss, vv = colorsys.rgb_to_hsv(float(r), float(g), float(b))
        if ss > 0.25 and vv > 0.22:
            bin_i = int(hh * 36) % 36
            hue_bins[bin_i] += (ss ** 1.6) * (vv ** 0.8)
    if float(hue_bins.max()) > 0.5:
        best_hue = (int(np.argmax(hue_bins)) + 0.5) / 36.0
    sr, sg, sb = colorsys.hsv_to_rgb(best_hue, 0.58, 0.98)
    spark_color = [round(sr, 3), round(sg, 3), round(sb, 3)]

    return {
        "aspect": round(w / float(h), 4),
        "closeupAnchor": closeup_anchor,
        "glintPoints": glints,
        "sparkColor": spark_color,
    }


def save_surface(path: Path, *planes: np.ndarray) -> None:
    """Send lossless texture bytes directly to WebGL without creating a viewable map."""
    rgba = np.empty((*planes[0].shape, 4), dtype=np.uint8)
    for channel, plane in enumerate(planes):
        rgba[..., channel] = np.round(np.clip(plane, 0, 1) * 255)
    rgba[..., 3] = 255
    path.write_bytes(gzip.compress(rgba.tobytes(), compresslevel=6, mtime=0))


# ---------------------------------------------------------------------------
# Native OpenGL GPU Renderer (Exact 1:1 Port of shaders.ts + layerBuilder.ts)
# ---------------------------------------------------------------------------

GL330_FULLSCREEN_VS = """#version 330 core
out vec2 vFrameUv;
void main() {
  vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  // In OpenGL FBO readback, row 0 is bottom; map top-down directly for zero-copy export.
  vFrameUv = vec2(p.x, p.y);
  gl_Position = vec4(2.0 * p - 1.0, 0.0, 1.0);
}
"""

GL330_PYRAMID_VS = """#version 330 core
out vec2 vUv;
void main() {
  vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  vUv = p;
  gl_Position = vec4(2.0 * p - 1.0, 0.0, 1.0);
}
"""

GL330_DILATE_H_FS = """#version 330 core
in vec2 vUv;
out vec4 outMask;
uniform sampler2D uData;
uniform vec2 uTexel;
uniform int uRadiusHero;
uniform int uRadiusFg;
void main() {
  int maxR = max(uRadiusHero, uRadiusFg);
  float mHero = 0.0;
  float mFg = 0.0;
  for (int k = -16; k <= 16; ++k) {
    if (k < -maxR || k > maxR) continue;
    vec2 uv = clamp(vUv + vec2(float(k) * uTexel.x, 0.0), vec2(0.0), vec2(1.0));
    vec2 rg = texture(uData, uv).rg;
    if (abs(k) <= uRadiusHero) mHero = max(mHero, max(rg.r, rg.g));
    if (abs(k) <= uRadiusFg) mFg = max(mFg, rg.g);
  }
  outMask = vec4(mHero, mFg, 0.0, 1.0);
}
"""

GL330_PUNCHOUT_V_FS = """#version 330 core
in vec2 vUv;
layout(location = 0) out vec4 outDistant;
layout(location = 1) out vec4 outMiddle;
uniform sampler2D uArt;
uniform sampler2D uDilatedH;
uniform vec2 uTexel;
uniform int uRadiusHero;
uniform int uRadiusFg;
void main() {
  int maxR = max(uRadiusHero, uRadiusFg);
  float mHero = 0.0;
  float mFg = 0.0;
  for (int k = -16; k <= 16; ++k) {
    if (k < -maxR || k > maxR) continue;
    vec2 uv = clamp(vUv + vec2(0.0, float(k) * uTexel.y), vec2(0.0), vec2(1.0));
    vec2 rg = texture(uDilatedH, uv).rg;
    if (abs(k) <= uRadiusHero) mHero = max(mHero, rg.r);
    if (abs(k) <= uRadiusFg) mFg = max(mFg, rg.g);
  }
  vec3 art = texture(uArt, vUv).rgb;
  float alphaDist = 1.0 - smoothstep(0.08, 0.42, mHero);
  float alphaMid = 1.0 - smoothstep(0.08, 0.42, mFg);
  outDistant = vec4(art * alphaDist, alphaDist);
  outMiddle = vec4(art * alphaMid, alphaMid);
}
"""


def load_gl330_card_fragment_shader() -> str:
    """Extract the canonical FRAGMENT_SHADER directly from template shaders.ts -> GLSL 330 core."""
    ts_path = SOURCE_TEMPLATE_DIR / "src" / "gl" / "shaders.ts"
    text = ts_path.read_text(encoding="utf-8")
    m = re.search(r"export const FRAGMENT_SHADER = /\* glsl \*/ `([\s\S]*?)`;", text)
    if not m:
        raise RuntimeError(f"Could not extract FRAGMENT_SHADER from {ts_path}")
    src = m.group(1)
    src = src.replace("#version 300 es", "#version 330 core")
    src = re.sub(r"precision\s+highp\s+(float|int);\n?", "", src)
    # In desktop GLSL 330 core, `noise2` is a reserved legacy built-in returning vec2.
    src = re.sub(r"\bnoise2\b", "hash21", src)
    return src


def build_axes_col_major(pitch_deg: float, yaw_deg: float, roll_deg: float) -> bytes:
    a = math.radians(pitch_deg)
    b = math.radians(yaw_deg)
    c = math.radians(roll_deg)
    cx, sx = math.cos(a), math.sin(a)
    cy, sy = math.cos(b), math.sin(b)
    cz, sz = math.cos(c), math.sin(c)
    mat = np.array(
        [
            cz * cy,
            sz * cy,
            -sy,
            cz * sy * sx - sz * cx,
            sz * sy * sx + cz * cx,
            cy * sx,
            cz * sy * cx + sz * sx,
            sz * sy * cx - cz * sx,
            cy * cx,
        ],
        dtype=np.float32,
    )
    return mat.tobytes()


class NativeCardGpuRenderer:
    """Offscreen hardware OpenGL 3.3+ renderer matching WebGL 2 CardRenderer pixel-for-pixel."""

    STUDIO_HEIGHT = 1350.0
    FOCAL = 3100.0
    TAU = math.tau

    def __init__(self) -> None:
        import moderngl

        self.ctx = moderngl.create_standalone_context()
        self.prog_h = self.ctx.program(vertex_shader=GL330_PYRAMID_VS, fragment_shader=GL330_DILATE_H_FS)
        self.prog_v = self.ctx.program(vertex_shader=GL330_PYRAMID_VS, fragment_shader=GL330_PUNCHOUT_V_FS)
        self.prog_card = self.ctx.program(
            vertex_shader=GL330_FULLSCREEN_VS,
            fragment_shader=load_gl330_card_fragment_shader(),
        )
        self.vao_h = self.ctx.vertex_array(self.prog_h, [])
        self.vao_v = self.ctx.vertex_array(self.prog_v, [])
        self.vao_card = self.ctx.vertex_array(self.prog_card, [])

        self._art_tex: Any = None
        self._data_tex: Any = None
        self._dist_tex: Any = None
        self._mid_tex: Any = None
        self._out_tex: Any = None
        self._out_fbo: Any = None
        self._out_size: tuple[int, int] = (0, 0)
        self._asset: dict[str, Any] = {}
        self._card_aspect: float = 2.0 / 3.0

    def _release_card_textures(self) -> None:
        for attr in ("_art_tex", "_data_tex", "_dist_tex", "_mid_tex"):
            t = getattr(self, attr)
            if t is not None:
                t.release()
                setattr(self, attr, None)

    def load_card(self, art_path: Path, data_path: Path, asset: dict[str, Any]) -> None:
        import moderngl

        self._release_card_textures()
        art_img = Image.open(art_path).convert("RGBA")
        w, h = art_img.size
        if data_path.suffix == ".bin":
            surface = gzip.decompress(data_path.read_bytes())
            if len(surface) != w * h * 4:
                raise ValueError("Invalid card surface dimensions")
        else:  # Read-only compatibility for standalone exports from v2.
            surface = Image.open(data_path).convert("RGBA").resize((w, h)).tobytes()

        self._art_tex = self.ctx.texture((w, h), 4, art_img.tobytes())
        self._art_tex.repeat_x = False
        self._art_tex.repeat_y = False
        self._art_tex.build_mipmaps()
        self._art_tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)

        self._data_tex = self.ctx.texture((w, h), 4, surface)
        self._data_tex.repeat_x = False
        self._data_tex.repeat_y = False
        self._data_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)

        # Build GPU visibility pyramids (identical to layerBuilder.ts)
        r_hero = min(16, max(2, int(round(w / 260.0))))
        r_fg = min(16, max(2, int(round(w / 280.0))))

        temp_h = self.ctx.texture((w, h), 4)
        temp_h.repeat_x = False
        temp_h.repeat_y = False
        temp_h.filter = (moderngl.LINEAR, moderngl.LINEAR)

        self._dist_tex = self.ctx.texture((w, h), 4)
        self._dist_tex.repeat_x = False
        self._dist_tex.repeat_y = False
        self._mid_tex = self.ctx.texture((w, h), 4)
        self._mid_tex.repeat_x = False
        self._mid_tex.repeat_y = False

        fbo_h = self.ctx.framebuffer(color_attachments=[temp_h])
        fbo_h.use()
        self.ctx.viewport = (0, 0, w, h)
        self._data_tex.use(location=0)
        self.prog_h["uData"].value = 0
        self.prog_h["uTexel"].value = (1.0 / w, 1.0 / h)
        self.prog_h["uRadiusHero"].value = r_hero
        self.prog_h["uRadiusFg"].value = r_fg
        self.vao_h.render(vertices=3)
        fbo_h.release()

        fbo_v = self.ctx.framebuffer(color_attachments=[self._dist_tex, self._mid_tex])
        fbo_v.use()
        self.ctx.viewport = (0, 0, w, h)
        self._art_tex.use(location=0)
        temp_h.use(location=1)
        self.prog_v["uArt"].value = 0
        self.prog_v["uDilatedH"].value = 1
        self.prog_v["uTexel"].value = (1.0 / w, 1.0 / h)
        self.prog_v["uRadiusHero"].value = r_hero
        self.prog_v["uRadiusFg"].value = r_fg
        self.vao_v.render(vertices=3)
        fbo_v.release()
        temp_h.release()

        self._dist_tex.build_mipmaps()
        self._dist_tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self._mid_tex.build_mipmaps()
        self._mid_tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)

        self._asset = asset
        self._card_aspect = w / float(h) if h > 0 else float(asset.get("aspect", 0.6667))

    def _ensure_output_fbo(self, width: int, height: int) -> None:
        if self._out_size == (width, height) and self._out_fbo is not None:
            return
        if self._out_fbo is not None:
            self._out_fbo.release()
        if self._out_tex is not None:
            self._out_tex.release()
        self._out_tex = self.ctx.texture((width, height), 3)
        self._out_fbo = self.ctx.framebuffer(color_attachments=[self._out_tex])
        self._out_size = (width, height)

    def render_record_frame_rgb(
        self,
        u: float,
        width: int,
        height: int,
        export_mode: float = 1.0,
        theme: float = 0.0,
        parallax: float = 1.38,
        foil: float = 1.12,
        frame_mode: int = 1,
    ) -> bytes:
        self._ensure_output_fbo(width, height)
        self._out_fbo.use()
        self.ctx.viewport = (0, 0, width, height)

        viewport_aspect = width / float(height)
        studio_h = self.STUDIO_HEIGHT
        studio_w = self.STUDIO_HEIGHT * max(0.4, viewport_aspect)

        if export_mode > 0.5:
            max_card_h = studio_h * 0.86
            max_card_w = studio_w * 0.84
            w = min(max_card_w, max_card_h * self._card_aspect)
            center_x = studio_w * 0.5
            center_y = studio_h * 0.5
        else:
            max_card_h = 780.0 if self._card_aspect >= 0.92 else 860.0
            max_card_w = studio_w * 0.68
            w = min(max_card_w, max_card_h * self._card_aspect)
            center_x = studio_w * 0.5
            center_y = studio_h * 0.455

        phase = u * self.TAU
        x = 0.68 * math.sin(phase)
        y = 0.34 * math.sin(2.0 * phase)
        pitch = -14.5 * y
        yaw = 22.0 * x
        roll = 2.6 * x + 0.7 * math.sin(phase)
        yaw_rad = math.radians(yaw)
        pitch_rad = math.radians(pitch)
        co = math.cos(yaw_rad)
        si = math.sin(yaw_rad)
        flare_near = 0.92 * math.exp(-(((x - 0.37) / 0.075) ** 2))
        flare_far = 0.86 * math.exp(-(((x + 0.48) / 0.072) ** 2))

        axis_x = center_x + ((w * w) / (4.0 * self.FOCAL)) * co * si
        axis_y = center_y - ((w * w) / (2.0 * self.FOCAL)) * math.sin(pitch_rad) * co

        self._art_tex.use(location=0)
        self._data_tex.use(location=1)
        self._dist_tex.use(location=2)
        self._mid_tex.use(location=3)

        p = self.prog_card
        p["uArt"].value = 0
        p["uData"].value = 1
        p["uDistant"].value = 2
        p["uMiddle"].value = 3
        p["uAngle"].value = (x, y)
        p["uPhase"].value = phase
        if "uTime" in p:
            p["uTime"].value = u * 6.0
        p["uParallax"].value = parallax
        p["uFoil"].value = foil
        p["uFrameMode"].value = frame_mode
        p["uTheme"].value = theme
        p["uExportMode"].value = export_mode
        p["uStudioSize"].value = (studio_w, studio_h)
        p["uAxes"].write(build_axes_col_major(pitch, yaw, roll))
        p["uAxis"].value = (axis_x, axis_y)
        p["uPaperWidth"].value = w
        p["uCardAspect"].value = self._card_aspect
        p["uRise"].value = 0.0
        p["uFlares"].value = (flare_near, flare_far)

        cx, cy = self._asset.get("closeupAnchor", [0.5, 0.34])
        glints = self._asset.get("glintPoints", [[0.48, 0.28], [0.52, 0.50], [0.65, 0.36]])
        sr, sg, sb = self._asset.get("sparkColor", [0.45, 0.86, 1.0])
        p["uCloseupAnchor"].value = (float(cx), float(cy))
        p["uGlintA"].value = (float(glints[0][0]), float(glints[0][1]))
        p["uGlintB"].value = (float(glints[1][0]), float(glints[1][1]))
        p["uGlintC"].value = (float(glints[2][0]), float(glints[2][1]))
        p["uSparkColor"].value = (float(sr), float(sg), float(sb))

        self.vao_card.render(vertices=3)
        return self._out_fbo.read(components=3, alignment=1)

    def release(self) -> None:
        self._release_card_textures()
        if self._out_fbo is not None:
            self._out_fbo.release()
        if self._out_tex is not None:
            self._out_tex.release()
        self.vao_h.release()
        self.vao_v.release()
        self.vao_card.release()
        self.prog_h.release()
        self.prog_v.release()
        self.prog_card.release()
        self.ctx.release()


def select_ffmpeg_encoder() -> list[str]:
    """Use Apple Silicon hardware VideoToolbox when available; fallback to high-quality libx264."""
    if platform.system() == "Darwin":
        try:
            out = subprocess.check_output(
                ["ffmpeg", "-hide_banner", "-encoders"], stderr=subprocess.DEVNULL, text=True
            )
            if "h264_videotoolbox" in out:
                return [
                    "-c:v",
                    "h264_videotoolbox",
                    "-b:v",
                    "14M",
                    "-maxrate",
                    "20M",
                    "-profile:v",
                    "high",
                    "-allow_sw",
                    "1",
                ]
        except Exception:
            pass
    return ["-c:v", "libx264", "-preset", "fast", "-crf", "15"]


def export_video_native(
    gpu: NativeCardGpuRenderer,
    art_path: Path,
    data_path: Path,
    asset: dict[str, Any],
    out_mp4: Path,
    fps: int = 60,
    duration: float = 6.0,
    width: int = 1080,
    height: int = 1350,
    white: bool = False,
) -> dict[str, Any]:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg not found in PATH. Install ffmpeg first (e.g. brew install ffmpeg).")

    t0 = time.perf_counter()
    w, h = even(width), even(height)
    total_frames = int(round(fps * duration))
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    gpu.load_card(art_path, data_path, asset)
    enc_args = select_ffmpeg_encoder()

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        *enc_args,
        "-pix_fmt",
        "yuv420p",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-colorspace",
        "bt709",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for i in range(total_frames):
            u = i / float(total_frames)
            raw = gpu.render_record_frame_rgb(u, w, h, export_mode=1.0, theme=float(white))
            proc.stdin.write(raw)
    finally:
        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed for {asset['id']} with exit code {ret}")

    elapsed = time.perf_counter() - t0
    size_mb = out_mp4.stat().st_size / (1024.0 * 1024.0)
    return {
        "card_id": asset["id"],
        "mp4": str(out_mp4),
        "resolution": f"{w}x{h}",
        "frames": total_frames,
        "size_mb": round(size_mb, 2),
        "seconds": round(elapsed, 2),
        "encoder": enc_args[1],
    }


# ---------------------------------------------------------------------------
# Studio Scaffolding & Manifest Helpers
# ---------------------------------------------------------------------------

def ensure_studio_scaffold(out_dir: Path, with_source: bool = False) -> Path:
    """Only dist/ is served. Keep source, model caches and prompts outside it."""
    dist = out_dir / "dist"
    if (dist / "index.html").exists() and not (dist / "cards/cards.json").is_file():
        raise SystemExit("Existing dist/ is not a holo-cards project. Choose a fresh --out directory.")
    if (out_dir / "cards/cards.json").is_file() and not (dist / "cards/cards.json").exists():
        raise SystemExit("This is a legacy studio. Run upgrade --source <old> --out <new> first.")
    for manifest_path in (dist / "cards/cards.json", out_dir / "public/cards/cards.json"):
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text())
            if any("surfaceUrl" not in item for item in manifest["cards"]):
                raise SystemExit("Legacy viewer. Run upgrade --source <old> --out <new> first.")
    if with_source and not (out_dir / "src/gl/cardRenderer.ts").exists():
        if (out_dir / "package.json").exists() or (out_dir / "index.html").exists():
            raise SystemExit("Choose a fresh --out directory for editable source.")
        shutil.copytree(SOURCE_TEMPLATE_DIR, out_dir, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("node_modules", "dist", ".vite"))
    if not (dist / "index.html").exists():
        shutil.copytree(DIST_TEMPLATE_DIR, dist, dirs_exist_ok=True)
    return dist / "cards"


def resolve_cards_root(out_dir: Path) -> Path:
    for root in (out_dir / "dist/cards", out_dir / "public/cards", out_dir / "cards"):
        if (root / "cards.json").is_file():
            return root
    raise SystemExit("No cards found. Run build first.")


def publish_card(cards_root: Path, entry: dict[str, Any], args: argparse.Namespace,
                 gpu: NativeCardGpuRenderer | None, number: int = 0) -> list[dict[str, Any]]:
    """Use matching URLs for the interactive card, its downloads and the source project."""
    slug = entry["id"]
    folder = cards_root / slug
    art = folder / Path(entry["artUrl"]).name
    surface = folder / "surface.bin"
    clips = {"feed": 1350, "story": 1920, "feed-white": 1350, "story-white": 1920}
    videos = []
    entry.pop("videos", None)
    # Render all cuts before enabling the menu. Never serve a partially written MP4.
    if gpu is not None:
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            urls = {}
            for name, height in clips.items():
                filename = f"{slug}-{name}.mp4"
                result = export_video_native(
                    gpu, art, surface, entry, Path(temp) / filename,
                    height=height, white=name.endswith("-white"),
                )
                result["mp4"] = str(folder / filename)
                videos.append(result)
                urls[name] = f"./cards/{slug}/{filename}"
            for item in videos:
                (Path(temp) / Path(item["mp4"]).name).replace(item["mp4"])
            entry["videos"] = urls
        # Preserve explicit legacy export requests, including custom resolutions.
        if args.video:
            prefix = f"{number:02d}_" if number else ""
            target = Path(args.export_dir).expanduser().resolve() / f"{prefix}{slug}.mp4"
            if (args.fps, args.duration, args.width, args.height) == (60, 6, 1080, 1350):
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(videos[0]["mp4"], target)
                videos.append({**videos[0], "mp4": str(target)})
            else:
                videos.append(export_video_native(gpu, art, surface, entry, target,
                    fps=args.fps, duration=args.duration, width=args.width, height=args.height))
    else:
        for name in clips:
            (folder / f"{slug}-{name}.mp4").unlink(missing_ok=True)

    upsert_manifest(cards_root, entry)
    project = cards_root.parent.parent
    if (project / "src/gl/cardRenderer.ts").is_file():
        public = project / "public/cards"
        if not (public / "cards.json").exists() or (args.cmd == "build" and args.with_source and number == 1):
            shutil.copytree(cards_root, public, dirs_exist_ok=True)
        else:
            shutil.copytree(folder, public / slug, dirs_exist_ok=True)
            shutil.copyfile(cards_root / "cards.json", public / "cards.json")
        if gpu is None:
            for name in clips:
                (public / slug / f"{slug}-{name}.mp4").unlink(missing_ok=True)
    return videos


def share_renderer(args: argparse.Namespace) -> NativeCardGpuRenderer | None:
    if args.no_video:
        return None
    try:
        if not shutil.which("ffmpeg"):
            raise RuntimeError("ffmpeg is missing")
        return NativeCardGpuRenderer()
    except Exception as exc:
        if args.video:
            raise
        print(f"Warning: video sharing unavailable ({exc}). Building the interactive card only.", file=sys.stderr)
        return None


def upsert_manifest(cards_root: Path, entry: dict[str, Any]) -> None:
    manifest_path = cards_root / "cards.json"
    if manifest_path.exists():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        data = {"defaultCard": "", "cards": []}
    cards = data.get("cards", [])
    replaced = False
    for idx, c in enumerate(cards):
        if c.get("id") == entry["id"]:
            cards[idx] = entry
            replaced = True
            break
    if not replaced:
        cards.append(entry)
    if not data.get("defaultCard"):
        data["defaultCard"] = entry["id"]
    data["cards"] = cards
    manifest_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def parse_box(spec: str) -> list[float]:
    parts = [float(x.strip()) for x in spec.split(",")]
    if len(parts) != 4:
        raise ValueError(f"Expected 4 numbers x1,y1,x2,y2, got: {spec}")
    return parts


def parse_point(spec: str) -> list[float]:
    parts = [float(x.strip()) for x in spec.split(",")]
    if len(parts) != 2:
        raise ValueError(f"Expected 2 numbers x,y, got: {spec}")
    return parts


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------

def cmd_build(args: argparse.Namespace) -> None:
    t_total = time.perf_counter()
    out_dir = Path(args.out).resolve()
    cards_root = ensure_studio_scaffold(out_dir, with_source=args.with_source)
    cache_dir = out_dir / ".holo-cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Prepare untouched source art copies first
    items: list[dict[str, Any]] = []
    for img_str in args.images:
        src_path = Path(img_str).expanduser().resolve()
        if not src_path.exists():
            raise FileNotFoundError(f"Image not found: {src_path}")
        slug = slugify(args.slug if (args.slug and len(args.images) == 1) else src_path.stem)
        card_dir = cards_root / slug
        card_dir.mkdir(parents=True, exist_ok=True)
        ext = src_path.suffix.lower() or ".png"
        art_dst = card_dir / f"art{ext}"
        if src_path != art_dst:
            shutil.copy2(src_path, art_dst)
        image = Image.open(art_dst).convert("RGB")
        items.append({"slug": slug, "ext": ext, "card_dir": card_dir, "image": image})

    # Staged batch execution: never keep Depth + BiRefNet + OpenGL in RAM simultaneously!
    hub = ModelHub(use_cpu=args.cpu, fast=args.fast)

    # Stage 1: Depth Anything V2 across all cards, then release session
    for it in items:
        it["t0"] = time.perf_counter()
        it["depth"] = predict_depth(hub, it["image"])
    hub.release_depth()

    # Stage 2: Dichotomous Matting (BiRefNet-lite default / RMBG-1.4 --fast) across all cards, then release session
    for it in items:
        it["matte"] = predict_matte(hub, it["image"])
    hub.release_matte()

    # Stage 3: save each material, then render its social cuts.
    gpu = share_renderer(args)
    manifest_existing = json.loads((cards_root / "cards.json").read_text(encoding="utf-8"))
    next_num = len(manifest_existing.get("cards", [])) + 1
    results: list[dict[str, Any]] = []
    video_results: list[dict[str, Any]] = []

    try:
        for it in items:
            slug = it["slug"]
            ext = it["ext"]
            card_dir = it["card_dir"]
            image = it["image"]
            w, h = image.size
            depth = it["depth"]
            matte = it["matte"]

            r_ch, g_ch, b_ch, qa = fuse_planes(
                image,
                matte,
                depth,
                feather=args.feather,
                keep_all_salient=args.keep_all_salient,
            )

            save_surface(card_dir / "surface.bin", r_ch, g_ch, b_ch)

            # Cache float maps so sub-second Tier-2 refinements never re-run matting or depth
            np.savez_compressed(
                cache_dir / f"{slug}.npz",
                depth=depth.astype(np.float16),
                matte=matte.astype(np.float16),
                r=r_ch.astype(np.float16),
                g=g_ch.astype(np.float16),
                b=b_ch.astype(np.float16),
            )

            meta = extract_card_metadata(image, r_ch, b_ch)
            title = args.title if (args.title and len(items) == 1) else titleize(slug)
            entry = {
                "id": slug,
                "title": title,
                "series": args.series,
                "number": f"No. {next_num:03d}",
                "rarity": args.rarity,
                "artUrl": f"./cards/{slug}/art{ext}",
                "surfaceUrl": f"./cards/{slug}/surface.bin",
                **meta,
            }
            next_num += 1
            video_results.extend(publish_card(cards_root, entry, args, gpu, len(results) + 1))
            results.append({
                "id": slug,
                "title": title,
                "dimensions": f"{w}x{h}",
                "viewer": f"?card={slug}",
                "qa": qa["status"],
                "seconds": round(time.perf_counter() - it["t0"], 2),
            })
    finally:
        if gpu is not None:
            gpu.release()

    report = {
        "ok": True,
        "studio_dir": str(out_dir),
        "viewer_dir": str(cards_root.parent),
        "total_seconds": round(time.perf_counter() - t_total, 2),
        "cards": results,
        "videos": video_results,
    }
    print(json.dumps(report, indent=2))


def cmd_refine(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    out_dir = Path(args.out).resolve()
    cards_root = resolve_cards_root(out_dir)
    cache_dir = out_dir / ".holo-cache"

    slug = slugify(args.slug)
    manifest_path = cards_root / "cards.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry = next((c for c in data.get("cards", []) if c["id"] == slug), None)
    if entry is None:
        raise SystemExit(f"Card '{slug}' not found in {manifest_path}")

    card_dir = cards_root / slug
    if not entry.get("surfaceUrl"):
        raise SystemExit("Legacy studio. Run upgrade --source <old> --out <new> first.")
    art_path = card_dir / Path(entry["artUrl"]).name
    data_path = card_dir / "surface.bin"

    image = Image.open(art_path).convert("RGB")
    w, h = image.size
    rgb = np.asarray(image, dtype=np.float32) / 255.0
    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]

    cache_file = cache_dir / f"{slug}.npz"
    if not cache_file.exists():
        raise SystemExit(f"Missing cache {cache_file}. Run `build` first.")
    cached = np.load(cache_file)
    depth = cached["depth"].astype(np.float32)
    matte = cached["matte"].astype(np.float32)
    r_ch = cached["r"].astype(np.float32)
    g_ch = cached["g"].astype(np.float32)
    b_ch = cached["b"].astype(np.float32)

    if args.reset:
        r_ch, g_ch, b_ch, _ = fuse_planes(image, matte, depth, feather=args.feather)

    if args.clear_fg:
        g_ch = np.zeros((h, w), dtype=np.float32)

    fg_boxes = [parse_box(b) for b in (args.fg_box or [])]
    hero_only_boxes = [parse_box(b) for b in (args.hero_only_box or [])]
    hero_add_boxes = [parse_box(b) for b in (args.hero_add_box or [])]
    hero_sub_boxes = [parse_box(b) for b in (args.hero_sub_box or [])]
    fg_points = [parse_point(p) for p in (args.fg_point or [])]

    prompts_cfg: dict[str, Any] | None = None
    if args.prompts:
        prompts_cfg = json.loads(Path(args.prompts).read_text(encoding="utf-8"))

    needs_sam = bool(fg_boxes or hero_only_boxes or hero_add_boxes or hero_sub_boxes or fg_points or prompts_cfg)
    if needs_sam:
        hub = ModelHub(use_cpu=args.cpu)
        sam_cache_file = cache_dir / f"{slug}.sam.npz"
        if sam_cache_file.exists():
            sam_cache = dict(np.load(sam_cache_file))
        else:
            sam_cache = compute_sam_embeddings(hub, image)
            np.savez_compressed(sam_cache_file, **sam_cache)

        if prompts_cfg is not None:
            r_new = np.zeros((h, w), dtype=np.float32)
            for part in prompts_cfg.get("hero_parts", []):
                m, _ = run_slimsam_prompt(
                    hub, sam_cache, box=part.get("box"), pos=part.get("pos"), neg=part.get("neg"), mask_idx=part.get("mask_idx")
                )
                r_new = np.maximum(r_new, m)
            if prompts_cfg.get("depth_hero_threshold") is not None:
                r_new = np.maximum(r_new, (depth >= float(prompts_cfg["depth_hero_threshold"])).astype(np.float32))
            if prompts_cfg.get("hero_parts"):
                r_ch = ndimage.binary_fill_holes(ndimage.binary_closing(r_new > 0.5, iterations=2)).astype(np.float32)
                r_ch = ndimage.gaussian_filter(r_ch, sigma=args.feather or 1.2)

            if "fg_parts" in prompts_cfg:
                g_new = np.zeros((h, w), dtype=np.float32)
                for part in prompts_cfg.get("fg_parts", []):
                    m, _ = run_slimsam_prompt(
                        hub, sam_cache, box=part.get("box"), pos=part.get("pos"), neg=part.get("neg"), mask_idx=part.get("mask_idx")
                    )
                    g_new = np.maximum(g_new, m)
                g_ch = ndimage.binary_fill_holes(ndimage.binary_closing(g_new > 0.5, iterations=1)).astype(np.float32)
                g_ch = ndimage.gaussian_filter(g_ch, sigma=max(0.8, (args.feather or 1.2) * 0.85))

        for box in fg_boxes:
            m, _ = run_slimsam_prompt(hub, sam_cache, box=box)
            m = ndimage.binary_fill_holes(ndimage.binary_closing(m > 0.5, iterations=1)).astype(np.float32)
            m = fast_guided_filter(luma, m, radius=4, eps=1e-3)
            g_ch = np.maximum(g_ch, ndimage.gaussian_filter(m, sigma=1.0))

        for pt in fg_points:
            m, _ = run_slimsam_prompt(hub, sam_cache, pos=[pt], mask_idx=1)
            m = ndimage.binary_fill_holes(m > 0.5).astype(np.float32)
            g_ch = np.maximum(g_ch, ndimage.gaussian_filter(m, sigma=1.0))

        if hero_only_boxes:
            r_only = np.zeros((h, w), dtype=np.float32)
            for box in hero_only_boxes:
                m, _ = run_slimsam_prompt(hub, sam_cache, box=box)
                m = ndimage.binary_fill_holes(ndimage.binary_closing(m > 0.5, iterations=2)).astype(np.float32)
                r_only = np.maximum(r_only, m)
            # Snap clean outer edges using artwork guided filter + light feather
            r_only = fast_guided_filter(luma, r_only, radius=max(4, w // 150), eps=1.5e-3)
            r_ch = np.clip(ndimage.gaussian_filter(r_only, sigma=args.feather or 1.0), 0.0, 1.0)
            # Recompute closeupAnchor & glintPoints onto the newly isolated hero unless manually overridden
            if not args.closeup:
                new_meta = extract_card_metadata(image, r_ch, b_ch)
                entry["closeupAnchor"] = new_meta["closeupAnchor"]
                entry["glintPoints"] = new_meta["glintPoints"]

        for box in hero_add_boxes:
            m, _ = run_slimsam_prompt(hub, sam_cache, box=box)
            m = ndimage.binary_fill_holes(ndimage.binary_closing(m > 0.5, iterations=1)).astype(np.float32)
            r_ch = np.maximum(r_ch, ndimage.gaussian_filter(m, sigma=0.9))

        for box in hero_sub_boxes:
            m, _ = run_slimsam_prompt(hub, sam_cache, box=box)
            m = ndimage.gaussian_filter(m, sigma=1.2)
            r_ch = np.clip(r_ch * (1.0 - m), 0.0, 1.0)

    if args.closeup:
        cx, cy = parse_point(args.closeup)
        entry["closeupAnchor"] = [round(cx, 3), round(cy, 3)]
    if args.title:
        entry["title"] = args.title
    if args.series:
        entry["series"] = args.series
    if args.rarity:
        entry["rarity"] = args.rarity
    save_surface(data_path, r_ch, g_ch, b_ch)
    np.savez_compressed(
        cache_file,
        depth=depth.astype(np.float16),
        matte=matte.astype(np.float16),
        r=r_ch.astype(np.float16),
        g=g_ch.astype(np.float16),
        b=b_ch.astype(np.float16),
    )

    gpu = share_renderer(args)
    try:
        videos = publish_card(cards_root, entry, args, gpu)
    finally:
        if gpu is not None:
            gpu.release()
    print(json.dumps({
        "ok": True, "id": slug, "viewer": f"?card={slug}", "videos": videos,
        "seconds": round(time.perf_counter() - t0, 2),
    }, indent=2))


def cmd_upgrade(args: argparse.Namespace) -> None:
    """Import legacy card art and refined surfaces into a separate clean viewer."""
    source = Path(args.source).resolve()
    out_dir = Path(args.out).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit("Choose an empty output directory. The existing viewer will be preserved.")
    legacy = resolve_cards_root(source)
    manifest = json.loads((legacy / "cards.json").read_text())
    if not manifest["cards"] or any("dataUrl" not in item for item in manifest["cards"]):
        raise SystemExit("Expected a v2 studio with existing card data.")
    cards = ensure_studio_scaffold(out_dir)
    cache = out_dir / ".holo-cache"
    cache.mkdir(exist_ok=True)
    gpu = share_renderer(args)
    videos = []
    try:
        for item in manifest["cards"]:
            slug = item["id"]
            if slugify(slug) != slug:
                raise SystemExit(f"Invalid legacy card ID: {slug}")
            folder = cards / slug
            folder.mkdir()
            old = legacy / slug
            art_name = Path(item["artUrl"]).name
            shutil.copyfile(old / art_name, folder / art_name)
            with Image.open(old / "data.png") as image:
                raw = image.convert("RGBA").tobytes()
            (folder / "surface.bin").write_bytes(gzip.compress(raw, compresslevel=6, mtime=0))
            for suffix in (".npz", ".sam.npz", ".prompts.json"):
                file = source / ".holo-cache" / (slug + suffix)
                if file.is_file():
                    shutil.copyfile(file, cache / file.name)
            item.pop("dataUrl")
            item.pop("subtitle", None)
            item["artUrl"] = f"./cards/{slug}/{art_name}"
            item["surfaceUrl"] = f"./cards/{slug}/surface.bin"
            videos.extend(publish_card(cards, item, args, gpu))
    finally:
        if gpu is not None:
            gpu.release()
    (cards / "cards.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"ok": True, "viewer_dir": str(cards.parent), "videos": videos}, indent=2))


def cmd_export(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    out_dir = Path(args.out).resolve()
    cards_root = resolve_cards_root(out_dir)
    manifest_path = cards_root / "cards.json"
    if not manifest_path.exists():
        raise SystemExit(f"Missing manifest: {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    cards = data.get("cards", [])
    if args.cards:
        wanted = {c.strip() for c in args.cards.split(",") if c.strip()}
        cards = [c for c in cards if c["id"] in wanted]
    if not cards:
        raise SystemExit("No matching cards to export.")

    exp_dir = Path(args.export_dir).expanduser().resolve()
    gpu = NativeCardGpuRenderer()
    exported: list[dict[str, Any]] = []
    try:
        for idx, asset in enumerate(cards, start=1):
            slug = asset["id"]
            card_dir = cards_root / slug
            art_path = card_dir / Path(asset["artUrl"]).name
            data_path = card_dir / ("surface.bin" if asset.get("surfaceUrl") else "data.png")
            mp4_path = exp_dir / f"{idx:02d}_{slug}.mp4"
            res = export_video_native(
                gpu,
                art_path,
                data_path,
                asset,
                mp4_path,
                fps=args.fps,
                duration=args.duration,
                width=args.width,
                height=args.height,
                white=args.background == "white",
            )
            exported.append(res)
    finally:
        gpu.release()

    print(
        json.dumps(
            {
                "ok": True,
                "export_dir": str(exp_dir),
                "total_seconds": round(time.perf_counter() - t0, 2),
                "videos": exported,
            },
            indent=2,
        )
    )


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def list_directory(self, path: str):
        self.send_error(404)
        return None

    def log_message(self, format: str, *args: object) -> None:
        return


def cmd_serve(args: argparse.Namespace) -> None:
    out_dir = Path(args.out).resolve()
    serve_dir = out_dir / "dist"
    if not (serve_dir / "index.html").is_file() or not (serve_dir / "cards/cards.json").is_file():
        raise SystemExit("Missing viewer. Run build in a fresh output directory first.")
    manifest = json.loads((serve_dir / "cards/cards.json").read_text())
    if any("surfaceUrl" not in card for card in manifest["cards"]):
        raise SystemExit("Legacy viewer. Run upgrade --source <old> --out <new> first.")
    handler = functools.partial(QuietHandler, directory=str(serve_dir))
    with http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler) as httpd:
        print(f"Holo Cards running at http://127.0.0.1:{httpd.server_port}/", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


def cmd_doctor(_args: argparse.Namespace) -> None:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "ort_providers": ort.get_available_providers(),
        "ffmpeg": shutil.which("ffmpeg"),
        "ffmpeg_encoder": select_ffmpeg_encoder()[1] if shutil.which("ffmpeg") else None,
        "dist_bundle_ready": (DIST_TEMPLATE_DIR / "index.html").exists(),
    }
    try:
        import moderngl

        ctx = moderngl.create_standalone_context()
        info["opengl_version"] = ctx.version_code
        info["opengl_renderer"] = ctx.info.get("GL_RENDERER")
        ctx.release()
    except Exception as exc:
        info["opengl_error"] = str(exc)
    print(json.dumps(info, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Holo Cards v3. Build a shareable holographic card.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Build 1 or more holo cards in one command.")
    p_build.add_argument("images", nargs="+", help="Input artwork path(s)")
    p_build.add_argument("--out", default=".", help="Target studio directory (default: .)")
    p_build.add_argument("--slug", default=None, help="Custom card ID (single image only)")
    p_build.add_argument("--title", default=None, help="Custom card title (single image only)")
    p_build.add_argument("--series", default="Series I")
    p_build.add_argument("--rarity", default="Holographic Foil")
    p_build.add_argument("--feather", type=float, default=None)
    p_build.add_argument("--keep-all-salient", action="store_true")
    p_build.add_argument("--with-source", action="store_true", help="Also scaffold editable Vite+TS template")
    p_build.add_argument("--fast", action="store_true", help="Use ultra-fast INT8 models (~2.5s/card) for quick drafts")
    p_build.add_argument("--cpu", action="store_true")
    p_build_media = p_build.add_mutually_exclusive_group()
    p_build_media.add_argument("--no-video", action="store_true", help="Interactive viewer only")
    p_build_media.add_argument("--video", action="store_true", help="Also save a separate MP4 in --export-dir")
    p_build.add_argument("--export-dir", default=str(Path.home() / "Downloads" / "holo-cards"))
    p_build.add_argument("--fps", type=int, default=60)
    p_build.add_argument("--duration", type=float, default=6.0)
    p_build.add_argument("--width", type=int, default=1080)
    p_build.add_argument("--height", type=int, default=1350)
    p_build.set_defaults(func=cmd_build)

    p_ref = sub.add_parser("refine", help="Refine an existing card and refresh its downloads.")
    p_ref.add_argument("slug", help="Card ID to refine")
    p_ref.add_argument("--out", default=".", help="Studio directory")
    p_ref.add_argument("--fg-box", action="append", help="Normalized x1,y1,x2,y2 box to add to G foreground")
    p_ref.add_argument("--fg-point", action="append", help="Normalized x,y point to add to G foreground")
    p_ref.add_argument("--hero-only-box", action="append", help="Replace R hero with SlimSAM mask(s) inside x1,y1,x2,y2 (ideal for dual-portrait collages)")
    p_ref.add_argument("--hero-add-box", action="append", help="Normalized x1,y1,x2,y2 box to union into R hero")
    p_ref.add_argument("--hero-sub-box", action="append", help="Normalized x1,y1,x2,y2 box to subtract from R hero")
    p_ref.add_argument("--clear-fg", action="store_true", help="Clear auto G channel before applying fg prompts")
    p_ref.add_argument("--reset", action="store_true", help="Reset R/G to automatic fusion before edits")
    p_ref.add_argument("--prompts", default=None, help="Optional V1-compatible .prompts.json file")
    p_ref.add_argument("--closeup", default=None, help="Override closeupAnchor x,y")
    p_ref.add_argument("--title", default=None)
    p_ref.add_argument("--series", default=None)
    p_ref.add_argument("--rarity", default=None)
    p_ref.add_argument("--feather", type=float, default=None)
    p_ref.add_argument("--cpu", action="store_true")
    p_ref_media = p_ref.add_mutually_exclusive_group()
    p_ref_media.add_argument("--no-video", action="store_true", help="Interactive viewer only")
    p_ref_media.add_argument("--video", action="store_true", help="Also save a separate MP4 in --export-dir")
    p_ref.add_argument("--export-dir", default=str(Path.home() / "Downloads" / "holo-cards"))
    p_ref.add_argument("--fps", type=int, default=60)
    p_ref.add_argument("--duration", type=float, default=6.0)
    p_ref.add_argument("--width", type=int, default=1080)
    p_ref.add_argument("--height", type=int, default=1350)
    p_ref.set_defaults(func=cmd_refine)

    p_exp = sub.add_parser("export", help="Export 60fps 4:5 seamless loop MP4s via native GPU.")
    p_exp.add_argument("--out", default=".", help="Studio directory")
    p_exp.add_argument("--cards", default=None, help="Comma-separated card IDs (default: all)")
    p_exp.add_argument("--export-dir", default=str(Path.home() / "Downloads" / "holo-cards"))
    p_exp.add_argument("--fps", type=int, default=60)
    p_exp.add_argument("--duration", type=float, default=6.0)
    p_exp.add_argument("--width", type=int, default=1080)
    p_exp.add_argument("--height", type=int, default=1350)
    p_exp.add_argument("--background", choices=("art", "white"), default="art")
    p_exp.set_defaults(func=cmd_export)

    p_upgrade = sub.add_parser("upgrade", help="Copy refined v2 cards into a new shareable viewer")
    p_upgrade.add_argument("--source", required=True)
    p_upgrade.add_argument("--out", required=True)
    p_upgrade.set_defaults(func=cmd_upgrade, no_video=False, video=False)

    p_srv = sub.add_parser("serve", help="Serve the studio locally (no Node/Vite needed).")
    p_srv.add_argument("--out", default=".", help="Studio directory")
    p_srv.add_argument("--port", type=int, default=5173)
    p_srv.set_defaults(func=cmd_serve)

    p_doc = sub.add_parser("doctor", help="Check local ONNX/OpenGL/ffmpeg capabilities.")
    p_doc.set_defaults(func=cmd_doctor)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
