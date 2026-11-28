"""Utilities for S1 semantic foreground/spine probability maps.

The S1 campaign stage trains dense two-channel models whose outputs are later
used both as component-tree surfaces and as evidence for candidate scoring.
This module intentionally contains only dependency-light data, geometry, and
cache helpers; model construction and CUDA training live in the Colab runner.
"""

from __future__ import annotations

import io
import json
import os
import zipfile
from pathlib import Path
from typing import Mapping, Sequence

import cv2
import numpy as np
from pycocotools import mask as mask_utils

IMAGE_SIZE = 2048
D4_VIEW_NAMES: tuple[str, ...] = (
    "orig",
    "hflip",
    "rot90",
    "rot90_hflip",
    "rot180",
    "rot180_hflip",
    "rot270",
    "rot270_hflip",
)


def disk_stats(img: np.ndarray) -> tuple[float, float, float]:
    """Return mean/std of bright solar-disk pixels and the threshold used.

    The threshold is 30% of the 99th intensity percentile. This normalization
    is descriptive statistics of one image only; it does not use label data.
    """
    if img.ndim != 2:
        raise ValueError(f"expected a grayscale image, got shape {img.shape}")
    threshold = 0.3 * float(np.percentile(img, 99))
    values = img[img > threshold].astype(np.float32)
    if values.size == 0:
        raise ValueError("image has no solar-disk pixels above the intensity threshold")
    return float(values.mean()), float(values.std() + 1e-6), threshold


def normalize(img: np.ndarray, mean: float, std: float) -> np.ndarray:
    """Normalize one uint8 image to float32 and clip outliers to [-6, 4]."""
    if std <= 0:
        raise ValueError(f"std must be positive, got {std}")
    x = (img.astype(np.float32) - np.float32(mean)) / np.float32(std)
    return np.clip(x, -6.0, 4.0).astype(np.float32, copy=False)


def _segmentation_to_mask(segmentation, height: int, width: int) -> np.ndarray:
    if isinstance(segmentation, dict):
        rle = dict(segmentation)
        if isinstance(rle.get("counts"), str):
            rle["counts"] = rle["counts"].encode("utf-8")
        return mask_utils.decode(rle).astype(np.uint8)
    if not isinstance(segmentation, list):
        return np.zeros((height, width), dtype=np.uint8)
    polygons = [p for p in segmentation if len(p) >= 6]
    if not polygons:
        return np.zeros((height, width), dtype=np.uint8)
    rles = mask_utils.frPyObjects(polygons, height, width)
    merged = mask_utils.merge(rles) if isinstance(rles, list) else rles
    return mask_utils.decode(merged).astype(np.uint8)


def rasterize_annotation_record(
    annotation: Mapping,
    height: int,
    width: int,
    spine_thickness: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize one COCO annotation as (foreground mask, spine mask)."""
    segmentation = annotation.get("segmentation", [])
    if isinstance(segmentation, str):
        segmentation = json.loads(segmentation)
    mask = _segmentation_to_mask(segmentation, height, width)
    spine = np.zeros((height, width), dtype=np.uint8)
    points = annotation.get("spine", [])
    if isinstance(points, str):
        points = json.loads(points)
    if points is not None and len(points) >= 4:
        xy = np.round(np.asarray(points, dtype=np.float64).reshape(-1, 2)).astype(np.int32)
        cv2.polylines(spine, [xy], False, 1, thickness=spine_thickness)
    return mask, spine


def rasterize_annotator_record(
    annotations: Sequence[Mapping],
    height: int,
    width: int,
    spine_thickness: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Union all instances in one annotator record.

    One annotator record is one opinion: multiple filaments are unioned before
    averaging across annotators, so a record never receives extra weight by
    drawing more instances.
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    spine = np.zeros((height, width), dtype=np.uint8)
    for annotation in annotations:
        if annotation.get("iscrowd", 0):
            continue
        one_mask, one_spine = rasterize_annotation_record(
            annotation, height, width, spine_thickness=spine_thickness
        )
        mask |= one_mask
        spine |= one_spine
    return mask, spine


def soft_targets_from_records(
    records: Sequence[Sequence[Mapping]],
    height: int,
    width: int,
    spine_thickness: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Mean annotator foreground/spine targets as float32 arrays in [0, 1]."""
    if not records:
        raise ValueError("at least one annotator record is required")
    fg_acc = np.zeros((height, width), dtype=np.float32)
    spine_acc = np.zeros((height, width), dtype=np.float32)
    for annotations in records:
        mask, spine = rasterize_annotator_record(
            annotations, height, width, spine_thickness=spine_thickness
        )
        fg_acc += mask.astype(np.float32)
        spine_acc += spine.astype(np.float32)
    return fg_acc / len(records), spine_acc / len(records)


def quantized_soft_targets(
    records: Sequence[Sequence[Mapping]],
    height: int,
    width: int,
    spine_thickness: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Annotator-mean targets quantized to uint8 for memory-mapped caches."""
    fg, spine = soft_targets_from_records(
        records, height, width, spine_thickness=spine_thickness
    )
    return (
        np.round(fg * 255).astype(np.uint8),
        np.round(spine * 255).astype(np.uint8),
    )


def _parse_d4_view(view: str) -> tuple[int, bool]:
    if view not in D4_VIEW_NAMES:
        raise ValueError(f"unknown D4 view: {view}")
    parts = view.split("_")
    base = parts[0]
    if base in {"orig", "hflip"}:
        k = 0
    elif base.startswith("rot"):
        k = int(base[3:]) // 90
    else:  # pragma: no cover - guarded by the membership check above
        raise ValueError(f"unknown D4 view: {view}")
    hflip = view == "hflip" or (len(parts) > 1 and parts[1] == "hflip")
    return k, hflip


def apply_d4(x: np.ndarray, view: str) -> np.ndarray:
    """Apply one of the eight D4 transforms over the last two dimensions."""
    k, hflip = _parse_d4_view(view)
    y = np.rot90(x, k, axes=(-2, -1)) if k else x
    if hflip:
        y = np.flip(y, axis=-1)
    return np.ascontiguousarray(y)


def invert_d4(x: np.ndarray, view: str) -> np.ndarray:
    """Invert :func:`apply_d4` over the last two dimensions."""
    k, hflip = _parse_d4_view(view)
    y = np.flip(x, axis=-1) if hflip else x
    y = np.rot90(y, -k, axes=(-2, -1)) if k else y
    return np.ascontiguousarray(y)


def fixed_threshold_instances(
    probability: np.ndarray,
    threshold: float = 0.5,
    min_area: int = 20,
    connectivity: int = 8,
) -> list[np.ndarray]:
    """Connected components of a fixed-threshold probability map.

    This is deliberately a baseline conversion, not the campaign's final
    instance-selection method. Components are returned largest first.
    """
    if probability.ndim != 2:
        raise ValueError(f"expected a 2-D probability map, got {probability.shape}")
    binary = (probability >= threshold).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=connectivity)
    components = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area >= min_area:
            components.append(labels == label)
    components.sort(key=lambda m: int(m.sum()), reverse=True)
    return components


def compressed_npz_bytes(arrays: Mapping[str, np.ndarray]) -> bytes:
    """Return deterministic deflate-compressed npz bytes for named arrays."""
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for name in sorted(arrays):
            buf = io.BytesIO()
            np.save(buf, arrays[name], allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            zf.writestr(info, buf.getvalue())
    return out.getvalue()


def write_compressed_npz(path: Path | str, arrays: Mapping[str, np.ndarray]) -> None:
    """Atomically write a deterministic compressed npz cache."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(compressed_npz_bytes(arrays))
    os.replace(tmp, path)


def encode_mask_list(masks: Sequence[np.ndarray]) -> list[dict]:
    """Encode boolean masks as pycocotools compressed-RLE dictionaries."""
    return [
        mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
        for mask in masks
    ]
